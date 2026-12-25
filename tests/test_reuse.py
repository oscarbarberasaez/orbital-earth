"""The reuse of the Earth's samples from frame to frame (EarthRenderer(reuse="world"),
orbital_worlds.fast.reuse) on a synthetic globe whose clouds are finer than a pixel (they flicker
in a render of few rays a pixel): its error and its flicker against a reference of 8 x 8 rays a
pixel, by bands of the image (the ground, the limb, the Earth's edge, the space around it),
against production's render (2 x 2 rays a pixel) on the same frames; the same frames from two
renderers; production's render to the bit where the reuse gives way (the surface guard, a cut);
the clouds' parallax followed and the light's lag put right; a new anchor on the way that costs
no frame more than its class; an odd width; the guard's hysteresis; no step in the error at a
jump of the camera; two cameras alternated, of the same size or not, and a zoom: production's
render; a vehicle's pixels seen through as if never hidden, uncovered as if never hidden, and its
move anchoring nothing; a fill after another view refused; scale < 1 production's render; its
options refused where it cannot run."""

import importlib.util

import numpy as np
import pytest
import torch

from orbital_worlds import Camera, CameraModel, EarthRenderer
from orbital_worlds.atmosphere import Atmosphere
from orbital_worlds.constants import EARTH_RADIUS
from orbital_worlds.globe import Globe, Texture

WHEN = "2026-09-22T12:00:00Z"
HAS_WARP = importlib.util.find_spec("warp") is not None
needs_warp = pytest.mark.skipif(not (HAS_WARP and torch.cuda.is_available()),
                                reason="needs warp-lang and a CUDA GPU")  # fmt: skip
# the devices of the tests: Warp's CPU backend runs the same kernels (the CI's, without a GPU),
# and a CUDA GPU
WARP_DEVICES = [pytest.param("cpu", marks=pytest.mark.skipif(not HAS_WARP,
                                                             reason="needs warp-lang")),
                pytest.param("cuda", marks=needs_warp)]  # fmt: skip
W, H = 192, 108  # the frames' size
FRAMES = 56  # the sequence's frames, the first 32 the history's warm-up (not measured)
WARM = 32
BUILD = 15  # "spread": the frames production's render serves from a cut (32 classes, 2 a frame)


def _globe(atm, height=1800, width=3600):
    """Land and ocean in blocks of 3 deg and broken clouds of 0.1 deg cells (~11 km, about a
    pixel of the frames below: a render of 1 or 2 x 2 rays a pixel reads them as noise that
    moves)."""
    rng = np.random.default_rng(7)
    lat = 90 - (np.arange(height) + 0.5) * 180 / height
    lon = -180 + (np.arange(width) + 0.5) * 360 / width
    land = ((np.floor(lat[:, None] / 3) + np.floor(lon[None, :] / 3)) % 2) == 0
    image = np.where(land[..., None], np.array([150, 120, 80], np.uint8),
                     np.array([2, 18, 60], np.uint8))  # fmt: skip
    ground = Texture.from_srgb(np.ascontiguousarray(image), atm.device, torch.float16)
    cells = rng.random((height, width)) < 0.35
    own = np.zeros((height, width, 3), np.float32)
    own[cells] = 0.6
    own = torch.as_tensor(own, device=atm.device)
    alpha = (torch.clamp((own[..., 1] - 0.03) / 0.05, 0, 1) * 255).to(torch.uint8)
    return Globe(ground, own, alpha, 2000.0, atm, {"volume_steps": 8}, dtype=torch.float16)


_PARTS = {}


def _renderer(reuse="none", reanchor="spread", quality="realtime", device="cuda"):
    """A warp renderer of the synthetic globe on `device` (the parts loaded once)."""
    if device not in _PARTS:
        atm = Atmosphere({"multiple_scattering": False, "steps": 8, "sun_steps": 8}, device)
        _PARTS[device] = {"atm": atm, "globe": _globe(atm)}
    parts = _PARTS[device]
    return EarthRenderer.from_parts(parts["globe"], None, parts["atm"], CameraModel(),
                                    backend="warp", quality=quality, reuse=reuse,
                                    reanchor=reanchor)  # fmt: skip


# a camera in low orbit (420 km) over the equator moving east at 0.009 deg a frame (1 km: low
# orbit's 7.6 km/s at 7.6 frames a second) and turning to the east (its view of the ground 3 N,
# 14 deg ahead, moving 0.363 deg a frame): the image moves ~1.6 px a frame, its top a third space
TRANSLATE, LOOK = 0.009, 0.363


def _cameras(n=FRAMES, jump_at=None, jump_deg=6.0):
    """The sequence's cameras; with `jump_at`, the view turned `jump_deg` further east from that
    frame on (a cut)."""
    cams = []
    for i in range(n):
        j = jump_deg if jump_at is not None and i >= jump_at else 0.0
        cams.append(Camera.over(0.0, 30.0 + TRANSLATE * i, 420e3, 3.0, 44.0 + LOOK * i + j, W, H,
                                50.0))  # fmt: skip
    return cams


def _sequence(r, cams, supersample=2):
    return [r.render(c, WHEN, supersample, as_tensor=True).clone() for c in cams]


_REFERENCES = {}


def _reference(device, cams, first=WARM - 1):
    """The reference (8 x 8 rays a pixel) of `cams` from frame `first` on (a render without the
    reuse has no history; the frames before, not scored, are None), made once a course."""
    key = (device, first, b"".join(np.asarray(v, float).tobytes()
                                   for c in cams
                                   for v in (c.position, c.rotation, c.K)))  # fmt: skip
    if key not in _REFERENCES:
        _REFERENCES[key] = [None] * first + _sequence(_renderer(device=device), cams[first:], 8)
    return _REFERENCES[key]


def _rays(cam, xy):
    """The rays (origin, unit directions) of reuse.camera_of's `cam` at the image positions xy."""
    o, m, k = cam
    d = np.concatenate([xy, np.ones((len(xy), 1))], 1) @ np.linalg.inv(k).T @ m.T
    return o, d / np.linalg.norm(d, axis=1, keepdims=True)


def _hit(o, d):
    """Where the rays meet the sphere (their closest approach where they miss it), and whether."""
    b = d @ o
    disc = b * b - (o @ o - EARTH_RADIUS * EARTH_RADIUS)
    return o + (-b - np.sqrt(np.maximum(disc, 0)))[:, None] * d, disc > 0


def _bands(cam):
    """The image's bands (bool, H x W) from the sphere: the ground (mu >= 0.28, more than 8 px
    from the frame's border), the ground within 8 px of the border (where the view uncovers
    ground), the limb (mu < 0.28), the Earth's edge (5 px each side), the space within 40 px of
    the Earth."""
    from orbital_worlds.fast import reuse

    c = reuse.camera_of(cam, 1.0)
    gx, gy = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    o, d = _rays(c, np.stack([gx.ravel(), gy.ravel()], 1))
    x, hit = _hit(o, d)
    mu = -(d * (x / np.linalg.norm(x, axis=1, keepdims=True))).sum(1)
    front = ((x - o) * d).sum(1) > 0
    earth = torch.as_tensor((hit & front).reshape(H, W))
    mu = torch.as_tensor(mu.reshape(H, W))
    edge = reuse._dilate(earth, 5) & reuse._dilate(~earth, 5)
    inner = torch.zeros_like(earth)
    inner[8:-8, 8:-8] = True
    return {"ground": earth & (mu >= 0.28) & inner & ~edge,
            "border": earth & (mu >= 0.28) & ~inner & ~edge, "limb": earth & (mu < 0.28) & ~edge,
            "edge": edge, "space": ~earth & reuse._dilate(earth, 40) & ~edge}  # fmt: skip


def _scores(frames, ref, cams):
    """Per band, over the frames after the warm-up: the error, mean |X - REF|, and the flicker,
    mean |(X_t - X_t-1) - (REF_t - REF_t-1)|, over the reference's mean on the ground (the
    luminance of the three channels' mean)."""
    lum = [f.mean(-1).cpu() for f in frames]
    rl = [None if f is None else f.mean(-1).cpu() for f in ref]
    bands = [_bands(c) for c in cams]
    scale = float(torch.stack([rl[i][bands[i]["ground"]].mean() for i in range(WARM, len(cams))])
                  .mean())  # fmt: skip
    out = {}
    for key in bands[0]:
        err = [float((lum[i] - rl[i])[bands[i][key]].abs().mean()) for i in range(WARM, len(cams))]
        fl = [float(((lum[i] - lum[i - 1]) - (rl[i] - rl[i - 1]))[bands[i][key] & bands[i - 1][key]]
                    .abs().mean()) for i in range(WARM + 1, len(cams))]  # fmt: skip
        out[key] = (np.mean(err) / scale, np.mean(fl) / scale, np.array(err) / scale)
    return out


@pytest.fixture(scope="module", params=WARP_DEVICES)
def smooth(request):
    """The smooth sequence on the device of the parameter: the reference (8 x 8 rays a pixel),
    production's (2 x 2) and the reuse's ("spread" and "whole") frames."""
    device = request.param
    cams = _cameras()
    made = {"ref": _reference(device, cams, BUILD),
            "production": _sequence(_renderer(device=device), cams)}  # fmt: skip
    for reanchor in ("spread", "whole"):
        r = _renderer("world", reanchor, device=device)
        made[reanchor] = _sequence(r, cams)
        made[reanchor + "_reuse"] = r.reuse
    made["cams"] = cams
    return made


# on the ground the reuse's error and flicker under GAIN x production's (measured on this
# sequence, "whole" and "spread" alike: 0.40 and 0.25 x); elsewhere under CEILING x production's
# error and flicker (measured: the ground the view uncovers at the frame's border 0.73 x the
# error, the limb 0.39 and 0.25 x, the Earth's edge 0.37 and 0.32 x, the space around it 1.0 x)
GAIN = (0.5, 0.5)
CEILING = {"border": 0.8, "limb": 0.6, "edge": 0.6, "space": 1.5}


@pytest.mark.parametrize("reanchor", ["spread", "whole"])
def test_the_reuse_beats_production_on_the_ground_and_holds_at_the_edges(smooth, reanchor):
    ref, cams = smooth["ref"], smooth["cams"]
    p = _scores(smooth["production"], ref, cams)
    x = _scores(smooth[reanchor], ref, cams)
    report = {k: (round(p[k][0], 4), round(x[k][0], 4), round(p[k][1], 4), round(x[k][1], 4))
              for k in p}  # fmt: skip
    print(reanchor, "band: (err P, err reuse, flicker P, flicker reuse)", report)
    # the ground: less error and less flicker than production
    assert x["ground"][0] < GAIN[0] * p["ground"][0], report
    assert x["ground"][1] < GAIN[1] * p["ground"][1], report
    # the border, the limb, the edge and the space: their own rays, under the ceiling x
    # production's error (and flicker but at the border)
    for key, top in CEILING.items():
        assert x[key][0] < top * p[key][0], (key, report)
        if key != "border":
            assert x[key][1] < max(top, 1.0) * p[key][1], (key, report)
    reuse = smooth[reanchor + "_reuse"]
    assert reuse.cuts == 0 and reuse.guarded == 0  # (a smooth move over the ground)


@pytest.mark.parametrize("reanchor", ["spread", "whole"])
def test_the_reuse_repeats_to_the_bit(smooth, reanchor):
    device = smooth["production"][0].device.type
    again = _sequence(_renderer("world", reanchor, device=device), smooth["cams"])
    assert all(torch.equal(a, b) for a, b in zip(again, smooth[reanchor], strict=True))


def _limb_view(pitch, lon=30.0):
    """A view of 5 deg from 3000 km up toward the limb, pitched up by `pitch` degrees: the Earth
    in 12 % of the image at 1.0, in 2.2 % at 1.285, in 0.9 % at 1.32."""
    import dataclasses

    a = np.radians(pitch)
    up = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    c = Camera.over(0.0, lon, 3.0e6, 0.0, lon + 47.0, W, H, 5.0)
    return dataclasses.replace(c, rotation=c.rotation @ up)


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reanchor", ["spread", "whole"])
def test_the_surface_guard_is_productions_render_to_the_bit(reanchor, device):
    """A view of the limb against space (under 2 % of the image on ground the reuse serves):
    production's render, to the bit, every frame."""
    cams = [_limb_view(1.32, 30.0 + 0.012 * i) for i in range(6)]
    r = _renderer("world", reanchor, device=device)
    from orbital_worlds.fast import reuse

    assert reuse.surface(reuse.camera_of(cams[0], r.stretch), W, H) < reuse.SURFACE_MIN
    got = _sequence(r, cams)
    want = _sequence(_renderer(device=device), cams)
    assert r.reuse.guarded == len(cams)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reanchor", ["spread", "whole"])
def test_the_surface_guard_holds_until_the_ground_passes_its_hysteresis(reanchor, device):
    """The guard's view (far above, looking toward the limb) pitched up and down: ground
    over 2.5 % of the image (no guard), under 2 % (the guard), between the two after it (the
    guard still: the hysteresis), over 2.5 % again (the guard left)."""
    from orbital_worlds.fast import reuse

    r = _renderer("world", reanchor, device=device)
    cams = [_limb_view(pitch) for pitch in (1.0, 1.32, 1.285, 1.0)]
    s = [reuse.surface(reuse.camera_of(c, r.stretch), W, H) for c in cams]
    lo, hi = reuse.SURFACE_MIN, reuse.SURFACE_MIN * reuse.SURFACE_HYSTERESIS
    assert s[0] > hi and s[1] < lo and lo < s[2] < hi, s
    guard = []
    for c in cams:
        r.render(c, WHEN, 2, as_tensor=True)
        guard.append(r.reuse.guard)
    assert guard == [False, True, True, False], (guard, s)


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reanchor", ["spread", "whole"])
def test_a_jump_is_productions_render_and_leaves_no_step(reanchor, device):
    """A cut (the view turned 6 deg further at frame 34, over 8 px): production's render to the
    bit at the cut ("whole") or until the new lattice is whole ("spread": 15 frames, the 16th
    the new lattice's); from the cut on, no frame's error on the ground over production's on the
    same frame (no step up past production's own level)."""
    from orbital_worlds.fast import reuse

    jump = 34
    cams = _cameras(jump_at=jump)
    a, b = (reuse.camera_of(c, 1.0) for c in cams[jump - 1:jump + 1])
    assert reuse.jump_px(a, b, W, H) > reuse.JUMP_PX
    r = _renderer("world", reanchor, device=device)
    got = _sequence(r, cams)
    want = _sequence(_renderer(device=device), cams)
    assert r.reuse.cuts == 1
    served = range(jump, jump + (BUILD if reanchor == "spread" else 1))
    for i in served:
        assert torch.equal(got[i], want[i]), i
    assert not torch.equal(got[served[-1] + 1], want[served[-1] + 1])  # the reuse again
    assert r.reuse.anchors == 2 and not r.reuse.ring.both()  # (the start's and the cut's)
    ref = _reference(device, cams)
    x = _scores(got, ref, cams)["ground"][2][jump - WARM:]
    p = _scores(want, ref, cams)["ground"][2][jump - WARM:]
    print(reanchor, "ground error from the cut: reuse", np.round(x, 4), "production",
          np.round(p, 4))  # fmt: skip
    assert (x <= p * (1 + 1e-6)).all(), (x, p)


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reanchor", ["spread", "whole"])
def test_the_lattice_drifted_from_the_pixels_stays_under_production(reanchor, monkeypatch, device):
    """The smooth course over 100 frames: the anchor's lattice drifts from this frame's pixel
    grid as the view's perspective changes (its deformation ~0.007 a frame here, 0.2 at ~frame
    60). The resolve's tent in this frame's pixels and a new anchor past REANCHOR_DEFORM keep
    the ground's error and flicker over the last 30 frames under production's; with the tent in
    the anchor's pixels and no anchor for the deformation (the drift unchecked) the error there
    is over production's. """
    from orbital_worlds.fast import reuse

    n, last = 100, 30
    cams = _cameras(n=n)
    ref = _reference(device, cams, n - last - 1)
    tail = slice(n - last - WARM, n)

    def score(frames):
        return _scores(frames[tail], ref[tail], cams[tail])["ground"]

    p = score(_sequence(_renderer(device=device), cams))
    r = _renderer("world", reanchor, device=device)
    x = score(_sequence(r, cams))
    # anchored for the deformation (the start's and at least one more; each one counted once)
    assert 1 <= r.reuse.deform_anchors <= r.reuse.anchors - 1, (r.reuse.deform_anchors,
                                                                r.reuse.anchors)  # fmt: skip
    monkeypatch.setattr(reuse, "SCALED", False)
    monkeypatch.setattr(reuse, "REANCHOR_DEFORM", float("inf"))
    old = score(_sequence(_renderer("world", reanchor, device=device), cams))
    print(reanchor, "ground (err, flicker) over the last frames: production", p[:2], "reuse", x[:2],
          "drift unchecked", old[:2])  # fmt: skip
    assert x[0] < p[0] and x[1] < p[1], (x[:2], p[:2])
    assert old[0] > p[0], (old[:2], p[:2])


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reanchor", ["spread", "whole"])
def test_a_camera_rolling_about_its_axis_keeps_the_lattice_sharp(reanchor, monkeypatch, device):
    """The camera of the smooth course held still and rolled about its optical axis, 0.3 deg a
    frame over 100 frames (30 deg): the lattice turns in this frame's pixels without deforming
    (no anchor for it, no cut), and the resolve's tent, carried by J^-1, turns with it: the
    ground's error and flicker over the last 30 frames under production's (measured 0.71 and
    0.56 x; with J^-1 transposed, the tent turned the other way, 0.76 and 0.63 x: a tent of a
    pixel's radius hardly minds its turn)."""
    import dataclasses

    n, last = 100, 30
    c0 = _cameras(n=1)[0]
    cams = []
    for i in range(n):
        a = np.radians(0.3 * i)
        roll = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0, 0, 1.0]])
        cams.append(dataclasses.replace(c0, rotation=c0.rotation @ roll))
    tail = slice(n - last - WARM, n)
    ref = _reference(device, cams, n - last - 1)

    def score(frames):
        return _scores(frames[tail], ref[tail], cams[tail])["ground"]

    p = score(_sequence(_renderer(device=device), cams))
    r = _renderer("world", reanchor, device=device)
    x = score(_sequence(r, cams))
    print(reanchor, "rolling, ground (err, flicker): production", p[:2], "reuse", x[:2],
          "anchors", r.reuse.anchors, "deformation", round(r.reuse.deform, 4))  # fmt: skip
    assert r.reuse.anchors == 1 and r.reuse.cuts == 0, (r.reuse.anchors, r.reuse.cuts)
    assert x[0] < 0.85 * p[0] and x[1] < 0.7 * p[1], (x[:2], p[:2])


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reanchor", ["spread", "whole"])
@pytest.mark.parametrize("change", ["hour", "night"])
def test_a_change_of_light_is_productions_render_then_a_new_anchor(reanchor, change, device):
    """The camera on its smooth course, the light changed at frame 34: the hour moved by 1 h (the
    Sun 15 deg further in the Earth's frame) or the night side's emissions switched off: a cut,
    production's render to the bit at the change ("whole") or until the new lattice is whole
    ("spread"), the reuse again after; from the change on (the hour), no frame's error on the
    ground over production's on the same frame (no trail of the old light)."""
    from datetime import timedelta

    from orbital_worlds.frames import as_utc

    at = 34
    cams = _cameras()
    hour = 1.0 if change == "hour" else 0.0
    whens = [as_utc(WHEN) + timedelta(hours=hour if i >= at else 0.0) for i in range(len(cams))]
    nights = [change != "night" or i < at for i in range(len(cams))]

    def run(r, ss=2, first=0):
        return [None] * first + [r.render(c, t, ss, night=n, as_tensor=True).clone() for c, t, n in
                                 list(zip(cams, whens, nights, strict=True))[first:]]  # fmt: skip

    r = _renderer("world", reanchor, device=device)
    got, want = run(r), run(_renderer(device=device))
    assert r.reuse.lit_cuts == 1 and r.reuse.cuts == 1, (r.reuse.lit_cuts, r.reuse.cuts)
    served = range(at, at + (BUILD if reanchor == "spread" else 1))
    for i in served:
        assert torch.equal(got[i], want[i]), i
    assert not torch.equal(got[served[-1] + 1], want[served[-1] + 1])  # the reuse again
    if change == "hour":
        ref = run(_renderer(device=device), 8, WARM - 1)
        x = _scores(got, ref, cams)["ground"][2][at - WARM:]
        p = _scores(want, ref, cams)["ground"][2][at - WARM:]
        print(reanchor, "ground error from the change: reuse", np.round(x, 4), "production",
              np.round(p, 4))  # fmt: skip
        assert (x <= p * (1 + 1e-6)).all(), (x, p)


@pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang")
def test_the_frames_geometric_checks_are_their_definitions():
    """jump_px, deformation, off_lattice and surface (written for speed: the rays' axes kept, the
    incidence from the discriminant, the singular values in closed form) against the same
    quantities computed a step at a time, over pairs of cameras near and far, the limb and space in
    view of some."""
    from orbital_worlds.fast import reuse

    w, h = 1920, 1080

    def grid(nx, ny):
        gx, gy = np.meshgrid((np.arange(nx) + 0.5) * w / nx, (np.arange(ny) + 0.5) * h / ny)
        return np.stack([gx.ravel(), gy.ravel()], 1)

    def ground(cam, xy):
        o, d = _rays(cam, xy)
        x, hit = _hit(o, d)
        mu = -(d * x).sum(1) / np.linalg.norm(x, axis=1)
        return x, hit & (((x - o) * d).sum(1) > 0), mu

    def project(cam, x):
        v = (x - cam[0]) @ np.linalg.inv(cam[1]).T @ cam[2].T
        return v[:, :2] / v[:, 2:], v[:, 2] > 0

    rng = np.random.default_rng(3)
    seen = {"limb": 0, "off": 0, "deformed": 0}
    for i in range(60):
        lat, lon, ahead = rng.uniform(-70, 70), rng.uniform(-180, 180), rng.choice([0.5, 8, 16])
        step = [0.0, 0.01, 0.5, 5.0][i % 4]
        a, b = (reuse.camera_of(Camera.over(lat, lon + s, 420e3, lat + 0.1, lon + s + ahead, w, h,
                                            50.0), 1.00336) for s in (0.0, step))  # fmt: skip

        x, on, mu = ground(b, grid(64, 36))
        served = on & (mu >= reuse.LIMB_MU + reuse.LIMB_BLEND)
        assert reuse.surface(b, w, h) == pytest.approx(served.mean(), abs=1e-12)
        p, front = project(a, x[on])
        inside = front & (np.abs(p - [w / 2, h / 2])
                          < [w / 2 + reuse.PAD, h / 2 + reuse.PAD]).all(1)
        off = 1 - inside.mean() if on.any() else 0.0
        assert reuse.off_lattice(a, b, w, h) == pytest.approx(off, abs=1e-12)

        xy = grid(16, 9)
        x, on, _ = ground(a, xy)
        p, front = project(b, x)
        move = np.linalg.norm(p - xy, axis=1)[on & front]
        assert reuse.jump_px(a, b, w, h) == pytest.approx(
            move.max() if len(move) else np.inf, rel=1e-9, abs=1e-6)  # fmt: skip

        xy = grid(32, 18)
        _, on, mu = ground(b, xy)
        xy = xy[on & (mu >= reuse.LIMB_MU + reuse.LIMB_BLEND)]
        spread = 0.0
        if len(xy):
            j = [project(a, ground(b, xy + e)[0])[0] - project(a, ground(b, xy - e)[0])[0]
                 for e in (np.array([0.5, 0]), np.array([0, 0.5]))]
            sv = np.linalg.svd(np.stack(j, -1), compute_uv=False)
            spread = np.percentile(np.abs(np.log(np.maximum(sv, 1e-9))).max(1), 95)
        assert reuse.deformation(a, b, w, h) == pytest.approx(spread, abs=1e-7)
        seen["limb"] += not on.all()
        seen["off"] += off > reuse.REANCHOR_OFF
        seen["deformed"] += spread > reuse.REANCHOR_DEFORM
    assert min(seen.values()) > 5, seen  # (the cases the checks are for)


@pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang")
def test_the_light_cut_follows_the_sun_and_the_night_side():
    """The light's check alone (no render): the Sun's move a frame in the Earth's frame over
    SUN_SPAN_DEG / CLASSES (the hour), or the night side's emissions switched."""
    from datetime import timedelta

    from orbital_worlds.fast import reuse
    from orbital_worlds.frames import as_utc

    r = object.__new__(reuse.WorldReuse)
    r.sun = r.night = None
    t = as_utc(WHEN)
    step = reuse.SUN_SPAN_DEG / reuse.CLASSES / 360.0 * 86400.0  # (s: the Sun's limit a frame)
    assert r._light(t, True) is False  # (the first frame)
    assert r._light(t + timedelta(seconds=0.5 * step), True) is False
    assert r._light(t + timedelta(seconds=2.0 * step), True) is True
    assert r._light(t + timedelta(seconds=2.0 * step), False) is True
    assert r._light(t + timedelta(seconds=2.0 * step), False) is False
    # the measured limit in time: a frame 0.25 s later holds, 1 s later cuts (4 s of the hour at
    # the terminator left the error under production's, 12 s did not; the limit 0.5 s a frame)
    t = t + timedelta(seconds=2.0 * step)
    assert r._light(t + timedelta(seconds=0.25), False) is False
    assert r._light(t + timedelta(seconds=1.25), False) is True


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reanchor", ["spread", "whole"])
def test_two_cameras_alternated_are_productions_render_and_build_nothing(reanchor, monkeypatch,
                                                                         device):  # fmt: skip
    """Two views of the course 6 deg apart, alternated each frame (two cameras served by one
    renderer): from the second frame on, production's render to the bit, and from the third
    no lattice class rendered (a cut after a cut: production's render alone, no new lattice
    begun for a view the next frame leaves)."""
    from orbital_worlds.fast import reuse

    a, b = _cameras(n=12), _cameras(n=12, jump_at=0)
    cams = [a[i] if i % 2 == 0 else b[i] for i in range(12)]
    count = []
    sample = reuse._View.sample

    def counted(self):
        count.append(len(frames))
        return sample(self)

    monkeypatch.setattr(reuse._View, "sample", counted)
    r = _renderer("world", reanchor, device=device)
    frames = []
    for c in cams:
        frames.append(r.render(c, WHEN, 2, as_tensor=True).clone())
    want = _sequence(_renderer(device=device), cams)
    for i in range(1, len(cams)):
        assert torch.equal(frames[i], want[i]), i
    assert [i for i in count if i >= 2] == [], count


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reanchor", ["spread", "whole"])
@pytest.mark.parametrize("change", ["size", "zoom"])
def test_another_image_size_or_zoom_every_frame_is_productions_render(reanchor, change,
                                                                      monkeypatch,
                                                                      device):  # fmt: skip
    """The image's size or intrinsics changed every frame (two cameras of different sizes
    alternated on the course; a zoom of 0.05 % a frame): a cut after a cut, as two cameras
    alternated, from the second frame on production's render to the bit, and from the third no
    lattice class rendered (not the whole lattice anew each frame)."""
    from orbital_worlds.fast import reuse

    if change == "size":
        small = [Camera.over(0.0, 30.0 + TRANSLATE * i, 420e3, 3.0, 44.0 + LOOK * i, 160, 90,
                             50.0) for i in range(12)]  # fmt: skip
        cams = [c if i % 2 == 0 else small[i] for i, c in enumerate(_cameras(n=12))]
    else:
        cams = [Camera.over(0.0, 30.0 + TRANSLATE * i, 420e3, 3.0, 44.0 + LOOK * i, W, H,
                            50.0 * (1 - 0.0005 * i)) for i in range(12)]  # fmt: skip
    count = []
    sample = reuse._View.sample

    def counted(self):
        count.append(len(frames))
        return sample(self)

    monkeypatch.setattr(reuse._View, "sample", counted)
    r = _renderer("world", reanchor, device=device)
    frames = []
    for c in cams:
        frames.append(r.render(c, WHEN, 2, as_tensor=True).clone())
    want = _sequence(_renderer(device=device), cams)
    for i in range(1, len(cams)):
        assert torch.equal(frames[i], want[i]), i
    assert [i for i in count if i >= 2] == [], count


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reanchor", ["spread", "whole"])
def test_one_change_of_image_size_is_a_cut(reanchor, device):
    """The course's camera at 192 x 108, then at 160 x 90 from frame 20 (one change of size): its
    frame production's render to the bit, then the reuse again at the new size (the counts kept
    across the change)."""
    big = _cameras(n=40)
    small = [Camera.over(0.0, 30.0 + TRANSLATE * i, 420e3, 3.0, 44.0 + LOOK * i, 160, 90, 50.0)
             for i in range(40)]  # fmt: skip
    cams = big[:20] + small[20:]
    r = _renderer("world", reanchor, device=device)
    got = _sequence(r, cams)
    want = _sequence(_renderer(device=device), cams)
    assert torch.equal(got[20], want[20])
    assert not torch.equal(got[-1], want[-1])  # the reuse again
    assert r.reuse.anchors >= 2, r.reuse.anchors


def _measured(device, cams, monkeypatch, reanchor="whole", **patches):
    """The reuse's frames of `cams`, the Ring's methods `patches` replaced."""
    from orbital_worlds.fast import reuse

    with monkeypatch.context() as m:
        for name, f in patches.items():
            m.setattr(reuse.Ring, name, f)
        got = _sequence(_renderer("world", reanchor, device=device), cams)
    return got


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_clouds_parallax_is_followed(monkeypatch, device):
    """A camera passing over the clouds at 1.5 km a frame (over the ring's 32 frames the clouds
    move over the ground by ~0.2 km, half a pixel): the ground's error with the older samples
    looked up where their cameras saw the clouds under that with the clouds taken as on the
    ground."""
    cams = [Camera.over(0.0, 30.0 + 0.0135 * i, 420e3, 0.0, 33.0 + 0.0135 * i, W, H, 8.0)
            for i in range(FRAMES)]  # fmt: skip
    ref = _reference(device, cams)

    def flat(self, cam):
        self.back.zero_()

    x = _scores(_measured(device, cams, monkeypatch), ref, cams)["ground"]
    old = _scores(_measured(device, cams, monkeypatch, parallax=flat), ref, cams)["ground"]
    print("ground (err, flicker) with the parallax", x[:2], "without", old[:2])
    assert x[0] < 0.8 * old[0], (x[:2], old[:2])


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_lights_lag_is_put_right(smooth, monkeypatch, device):
    """The smooth course: the image's mean light against the reference's, on the ground and the
    limb, nearer with the ring's lag put right than without: over the frames after the warm-up
    ("whole") and over the first ten of a ring built 2 classes a frame ("spread")."""
    if smooth["production"][0].device.type != device:
        pytest.skip("the sequence of the other device")
    cams, ref = smooth["cams"], smooth["ref"]

    def none(self, res, idx=None):
        return None

    def bias(frames, first=WARM, last=FRAMES):
        off = []
        for i in range(first, last):
            b = _bands(cams[i])
            b = (b["ground"] | b["limb"]).to(ref[i].device)
            off.append(float((frames[i] - ref[i])[b].mean() / ref[i][b].mean()))
        return abs(np.mean(off))

    x = bias(smooth["whole"])
    old = bias(_measured(device, cams, monkeypatch, lag=none))
    print("mean light off the reference: with the lag put right", x, "without", old)
    assert x < 0.5 * old, (x, old)
    new = (BUILD, BUILD + 10)
    x = bias(smooth["spread"], *new)
    old = bias(_measured(device, cams, monkeypatch, "spread", lag=none), *new)
    print("the first frames of a ring built 2 classes a frame: with", x, "without", old)
    assert x < 0.5 * old, (x, old)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_a_new_anchor_costs_no_frame_more_than_its_own_class(monkeypatch, device):
    """The smooth course over 100 frames ("whole"): the lattice anchored again on the way, every
    frame but the first renders one class of half the image's width, and the new anchor's first
    frames show no step (each one's change from the frame before as the others')."""
    from orbital_worlds.fast import reuse

    count, at, frames = {}, [], []
    sample, move = reuse._View.sample, reuse.Ring.move_anchor

    def counted(self):
        count[len(frames)] = count.get(len(frames), 0) + 1
        return sample(self)

    def moved(self, anchor):
        at.append(len(frames))
        return move(self, anchor)

    monkeypatch.setattr(reuse._View, "sample", counted)
    monkeypatch.setattr(reuse.Ring, "move_anchor", moved)
    r = _renderer("world", "whole", device=device)
    cams = _cameras(n=100)
    for c in cams:
        frames.append(r.render(c, WHEN, 2, as_tensor=True).clone())
    assert at and r.reuse.anchors == 1 + len(at)
    assert count.pop(0) == reuse.CLASSES and set(count.values()) == {1}, count
    assert r.reuse.ring.lw == W // reuse.SPAN
    change = [float((b - a).abs().mean()) for a, b in zip(frames, frames[1:], strict=False)]
    usual = np.median(change[WARM:])
    assert max(change[i - 1] for i in at) < 1.2 * usual, (at, usual)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_an_image_of_odd_width_is_served(device):
    """An image whose width the lattice's step does not divide: its frames close to those of the
    reference, to the last column."""
    cams = [Camera.over(0.0, 30.0 + TRANSLATE * i, 420e3, 0.0, 33.0 + TRANSLATE * i, 161, 90, 30.0)
            for i in range(20)]  # fmt: skip
    x = _sequence(_renderer("world", "whole", device=device), cams)[-1]
    ref = _sequence(_renderer(device=device), cams[-1:], 8)[0]
    p = _sequence(_renderer(device=device), cams[-1:])[0]
    assert (x - ref).abs().mean() < (p - ref).abs().mean()
    assert (x - ref)[:, -8:].abs().mean() < 1.5 * (p - ref)[:, -8:].abs().mean()


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_pixels_hidden_then_seen_are_filled(device):
    """render_behind with pixels left out (a vehicle): the reuse's frame and its later(need)
    fill the pixels seen afterwards; those never shown stay 0."""
    cams = _cameras(n=20)
    r = _renderer("world", "whole", device=device)
    hidden = torch.zeros((H, W), dtype=torch.bool, device=device)
    hidden[40:70, 80:120] = True
    for c in cams[:-1]:
        r.render(c, WHEN, 2, as_tensor=True)
    image, later = r.render_behind(cams[-1], WHEN, hidden, 2)
    assert later is not None
    assert float(image[hidden].abs().max()) == 0.0
    assert float(image[~hidden].mean(-1).min()) >= 0.0
    need = torch.zeros_like(hidden)
    need[50:60, 90:100] = True
    assert later(need) is True
    assert bool((image[need].mean(-1) > 0).all())
    assert float(image[hidden & ~need].abs().max()) == 0.0


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("fit", [1, 50])
def test_the_own_rays_past_their_buffer_are_the_same_to_the_bit(monkeypatch, device, fit):
    """The limb's own rays (4 or 16 a pixel) with a buffer for `fit` pixels alone, the rest a
    thread each: the same frames, and the same pixels filled after."""
    cam = Camera.over(0.0, 30.0, 420e3, 0.0, 44.0, W, H, 50.0)
    hidden = torch.zeros((H, W), dtype=torch.bool, device=device)
    hidden[:60, 80:120] = True  # (over the limb)
    past = []

    def run(limit):
        r = _renderer("world", "whole", device=device)
        r.render(cam, WHEN, 2, as_tensor=True)
        r._fast.options.adaptive = False
        own = r._fast.compact

        def compact(mask, fit=None):
            listed = own(mask, limit if fit is not None and limit else fit)
            if limit and listed.over is not None:
                past.append(int(listed.over.sum()))
            return listed

        monkeypatch.setattr(r._fast, "compact", compact)
        for _ in range(3):
            image, later = r.render_behind(cam, WHEN, hidden, 2)
        first = image.clone()
        assert later(hidden.clone()) is True
        return first, image.clone()

    whole, short = run(None), run(fit)
    assert max(past) > 100, past  # (the limb in view, the buffer passed)
    assert torch.equal(whole[0], short[0]) and torch.equal(whole[1], short[1])


@needs_warp
@pytest.mark.parametrize("reanchor", ["spread", "whole"])
def test_a_frame_of_the_reuse_does_not_wait_for_the_gpu(reanchor):
    """No operation that waits for the GPU's queue (torch.nonzero, .item(), a blocking copy) in a
    frame the reuse serves, nor in the fill of what a vehicle leaves: the server's thread goes on
    while the frame is drawn."""
    cams = _cameras(n=24)
    r = _renderer("world", reanchor)
    hidden = torch.zeros((H, W), dtype=torch.bool, device="cuda")
    hidden[40:70, 80:120] = True
    need = torch.zeros_like(hidden)
    need[40:70, 80:90] = True
    for c in cams[:20]:
        r.render(c, WHEN, 2, as_tensor=True)
    try:
        torch.cuda.set_sync_debug_mode("error")
        for c in cams[20:]:
            image, later = r.render_behind(c, WHEN, hidden, 2)
            assert later is not None and later(need.clone()) is True
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert float(image[need].mean()) > 0


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_pixels_seen_through_a_vehicle_are_as_if_never_hidden(device):
    """A vehicle hides pixels in two frames, all of them seen through after (later(need) with
    need = hidden: the vehicle's own pixels transparent): those frames and the next ones are the
    frames never hidden (the pixels' samples pushed into the lattice's history), but for the
    light's lag, measured without the pixels hidden: 0.3 % of the block's mean."""
    cams = _cameras(n=26)

    def run(hide):
        r = _renderer("world", "spread", device=device)
        out = []
        for i, c in enumerate(cams):
            if hide and i in (18, 19):
                hidden = torch.zeros((H, W), dtype=torch.bool, device=device)
                hidden[40:70, 80:120] = True
                image, later = r.render_behind(c, WHEN, hidden, 2)
                assert later(hidden.clone()) is True
                out.append(image.clone())
            else:
                out.append(r.render(c, WHEN, 2, as_tensor=True).clone())
        return out

    never, seen = run(False), run(True)
    for i in range(18, len(cams)):
        block = never[i][40:70, 80:120]
        off = float((block - seen[i][40:70, 80:120]).abs().mean() / block.mean())
        assert off < 3e-3, (i, off)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_ground_a_vehicle_leaves_is_as_if_never_hidden(device):
    """A vehicle hides a block of the Earth for 12 frames, never seen through (no fill), then
    leaves: the uncovered block in the next 32 frames within 2 % of the frames never hidden (the
    hidden pixels' samples kept out of the lattice's history, which renews over 32 frames)."""
    cams = _cameras(n=60)
    block = torch.zeros((H, W), dtype=torch.bool, device=device)
    block[40:70, 80:120] = True

    def run(hide):
        r = _renderer("world", "spread", device=device)
        out = []
        for i, c in enumerate(cams):
            if hide and 16 <= i < 28:
                out.append(r.render_behind(c, WHEN, block.clone(), 2)[0].clone())
            else:
                out.append(r.render(c, WHEN, 2, as_tensor=True).clone())
        return out

    never, left = run(False), run(True)
    off = [float((left[i][block] - never[i][block]).abs().mean() / never[i][block].abs().mean())
           for i in range(28, 60)]  # fmt: skip
    assert max(off) < 0.02, np.round(off, 4)


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reuse", ["world", "none"])
@pytest.mark.parametrize("between", ["another camera", "the next frame"])
def test_a_fill_after_another_view_does_nothing(reuse, between, device):
    """render_behind's fill once the renderer has rendered another view (another camera's
    frame, the next frame of the course): False, the image left as it was, with the reuse as
    without it."""
    cams = _cameras(n=20)
    hidden = torch.zeros((H, W), dtype=torch.bool, device=device)
    hidden[40:70, 80:120] = True
    r = _renderer(reuse, "whole", device=device)
    for c in cams[:-2]:
        r.render(c, WHEN, 2, as_tensor=True)
    image, later = r.render_behind(cams[-2], WHEN, hidden, 2)
    assert later is not None
    if reuse == "world":  # (the reuse's frame, not production's)
        assert type(getattr(later, "__self__", None)).__name__ == "_View"
    before = image.clone()
    other = _cameras(n=20, jump_at=0)[-2] if between == "another camera" else cams[-1]
    r.render(other, WHEN, 2, as_tensor=True)
    assert later(hidden.clone()) is False
    assert torch.equal(image, before)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_a_vehicle_moving_over_the_ground_does_not_anchor_the_lattice_again(device):
    """A vehicle sliding 2 px a frame across the Earth (render_behind's hidden pixels) leaves the
    ground it uncovers short of history; that is the vehicle's, not the lattice's drift, and a
    new anchor would not mend it: over 60 frames the lattice is anchored as often as without the
    vehicle (with the uncovered ground counted, twice as often)."""

    def anchors(vehicle):
        r = _renderer("world", "spread", device=device)
        for i, c in enumerate(_cameras(n=60)):
            hidden = torch.zeros((H, W), dtype=torch.bool, device=device)
            if vehicle:
                hidden[50:95, 20 + 2 * i : 60 + 2 * i] = True
            r.render_behind(c, WHEN, hidden, 2)
        return r.reuse.anchors

    alone, behind = anchors(False), anchors(True)
    assert behind == alone, (behind, alone)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_reuse_leaves_a_smaller_scale_to_production(device):
    """render and render_behind at scale < 1 (production's rays at a fraction of the resolution,
    resampled): production's render to the bit, the reuse not run."""
    cams = _cameras(n=4)
    hidden = torch.zeros((H, W), dtype=torch.bool, device=device)
    hidden[40:70, 80:120] = True

    def run(r):
        out = [r.render(c, WHEN, 2, as_tensor=True, scale=0.5).clone() for c in cams]
        return out + [r.render_behind(cams[-1], WHEN, hidden, 2, scale=0.5)[0].clone()]

    r = _renderer("world", "whole", device=device)
    got, want = run(r), run(_renderer(device=device))
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    assert r.reuse.frames == 0 and r.reuse.size is None


def test_the_reuse_options_are_checked():
    atm = Atmosphere({"multiple_scattering": False, "steps": 8, "sun_steps": 8}, "cpu")
    globe = _globe(atm, 90, 180)
    with pytest.raises(ValueError):
        EarthRenderer.from_parts(globe, None, atm, CameraModel(), reuse="screen")
    with pytest.raises(ValueError):
        EarthRenderer.from_parts(globe, None, atm, CameraModel(), reanchor="half")
    with pytest.raises(ValueError, match="warp backend"):  # the torch backend
        EarthRenderer.from_parts(globe, None, atm, CameraModel(), reuse="world")
    r = EarthRenderer.from_parts(globe, None, atm, CameraModel())
    assert r.reuse is None


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_reuse_refuses_the_exact_jitter(device):
    """The lattice's rays need the hash jitter (each sample's offsets fixed by its point)."""
    import gc

    _renderer(device=device)
    parts = _PARTS[device]
    with pytest.raises(ValueError, match="hash jitter"):
        EarthRenderer.from_parts(parts["globe"], None, parts["atm"], CameraModel(),
                                 backend="warp", jitter="exact", reuse="world")  # fmt: skip
    # the renderer the error left half made is held by a cycle through the traceback: freed
    # now, not by a later collection in the middle of another test's CUDA graph capture
    gc.collect()
    if device == "cuda":
        torch.cuda.synchronize()


def test_the_server_leaves_the_rays_to_the_reuse():
    """A request's supersampling "grazing" is the server's own placing of rays; under the reuse
    the reuse places them, and the server renders as for "all" (the reuse's frame)."""
    from orbital_worlds.server import Session

    class Renderer:
        _fast, reuse = object(), None

    session = object.__new__(Session)
    session.renderer = Renderer()
    req = {"supersample": 2, "supersample_where": "grazing", "scale": 1.0}
    assert session._where(req) == "grazing"
    session.renderer.reuse = object()
    assert session._where(req) == "all"


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_a_camera_given_in_eci_has_the_frames_of_the_same_camera_in_ecef(device):
    """The reuse takes a camera in ECI at the frame's time (as the renderer without it): the
    frames of the sequence's cameras given in ECI are those of the same cameras in ECEF."""
    import dataclasses

    from orbital_worlds.frames import eci_to_ecef

    m = np.asarray(eci_to_ecef(WHEN), float)
    cams = _cameras(n=20)
    eci = [dataclasses.replace(c, position=m.T @ np.asarray(c.position, float),
                               rotation=m.T @ np.asarray(c.rotation, float), frame="eci")
           for c in cams]  # fmt: skip
    a = _sequence(_renderer("world", "whole", device=device), cams)
    b = _sequence(_renderer("world", "whole", device=device), eci)
    worst = max(float((x.float() - y.float()).abs().max()) for x, y in zip(a, b, strict=True))
    assert worst <= 1e-3, worst


@pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang")
@pytest.mark.parametrize("r", [2, 4, 12, 40])  # (a pass an axis; two for 25 = 5^2 and 81 = 9^2)
def test_a_mask_grows_by_its_square(r):
    from orbital_worlds.fast.reuse import _dilate

    g = torch.Generator().manual_seed(r)
    mask = torch.rand((120, 170), generator=g) > 0.999
    mask[0, 0] = mask[-1, -1] = True
    grown = torch.zeros_like(mask)
    for y, x in mask.nonzero().tolist():
        grown[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1] = True
    assert torch.equal(_dilate(mask, r), grown)


@pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang")
def test_a_view_of_ground_alone_is_told_by_its_corners():
    """all_ground (it spares the edge's search) against the incidence of every pixel's ray, over
    views from straight down to the limb: never said of an image with a pixel in the limb's band
    or in space, and said of most of those without."""
    from orbital_worlds.fast import reuse

    w, h = 96, 54
    gx, gy = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    xy = np.stack([gx.ravel(), gy.ravel()], 1)
    rng = np.random.default_rng(5)
    told = {True: 0, False: 0}
    missed = 0
    for i in range(200):
        lat, lon = rng.uniform(-70, 70), rng.uniform(-180, 180)
        height = [300e3, 420e3, 1200e3, 36000e3][i % 4]
        cam = Camera.over(lat, lon, height, lat + rng.uniform(0.01, 15), lon + rng.uniform(0, 5),
                          w, h, rng.uniform(5, 60))  # fmt: skip
        cam = reuse.camera_of(cam, 1.00336)
        o, d = _rays(cam, xy)
        x, on = _hit(o, d)
        mu = -(d * x).sum(1) / np.linalg.norm(x, axis=1)
        whole = bool((on & (((x - o) * d).sum(1) > 0)
                      & (mu >= reuse.LIMB_MU + reuse.LIMB_BLEND)).all())  # fmt: skip
        said = reuse.all_ground(cam, w, h)
        told[said] += 1
        assert whole or not said
        missed += whole and not said
    assert min(told.values()) > 30 and missed < 10, (told, missed)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_edge_not_looked_for_is_the_same_image_to_the_bit(monkeypatch, device):
    from orbital_worlds.fast import reuse

    cams = [Camera.over(0.0, 30.0 + 0.009 * i, 420e3, 0.5, 31.0 + 0.01 * i, W, H, 30.0)
            for i in range(6)]  # fmt: skip
    hidden = torch.zeros((H, W), dtype=torch.bool, device=device)
    hidden[30:60, 40:90] = True

    def run():
        r = _renderer("world", "whole", device=device)
        out = _sequence(r, cams)
        image, later = r.render_behind(cams[-1], WHEN, hidden, 2)
        assert later(hidden)
        return [*out, image.clone()]

    assert reuse.all_ground(reuse.camera_of(cams[0], 1.0), W, H)
    a = run()
    monkeypatch.setattr(reuse, "all_ground", lambda *_: False)
    for x, y in zip(a, run(), strict=True):
        assert torch.equal(x, y)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_kept_launches_are_warps_own(device):
    """launch.Launcher against wp.launch: arrays, numbers, a vector and a struct changed or not
    from call to call, the struct changed in place, another size, and none."""
    import gc

    import warp as wp

    from orbital_worlds.fast.launch import Launcher

    @wp.struct
    class Scale:
        by: float
        of: wp.array(dtype=float)

    @wp.kernel(module="unique")
    def add(a: wp.array(dtype=float), k: int, x: float, v: wp.vec3, s: Scale,
            out: wp.array(dtype=float)):  # fmt: skip
        i = wp.tid()
        out[i] = a[i] * float(k) + x + v[1] + s.by * s.of[i]

    launch = Launcher()
    rng = np.random.default_rng(0)

    def numbers():
        return wp.array(rng.random(8), dtype=float, device=device)

    s = Scale()
    s.by, s.of = 2.0, numbers()
    a = numbers()
    for i in range(12):
        if i % 3 == 0:
            a = numbers()  # (the last one let go: its address may be the next one's)
            gc.collect()
        if i % 4 == 1:
            s.by = float(i)  # (in place)
        if i == 7:
            s = Scale()
            s.by, s.of = 0.5, numbers()
        n = 8 if i < 9 else 5
        args = [a, i // 2, 0.5 * (i // 5), wp.vec3(0.0, float(i % 2), 0.0), s]
        got, true = (wp.zeros(8, dtype=float, device=device) for _ in range(2))
        launch(add, dim=n, inputs=[*args, got], device=device)
        wp.launch(add, dim=n, inputs=[*args, true], device=device)
        assert np.array_equal(got.numpy(), true.numpy())
    launch(add, dim=0, inputs=[*args, got], device=device)
    assert np.array_equal(got.numpy(), true.numpy())
    with pytest.raises(ValueError, match="arguments"):
        launch(add, dim=n, inputs=args, device=device)


@pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang")
@pytest.mark.parametrize("r1", [0.625, 0.68, 0.75])  # (the reach with each number of frames)
def test_the_column_left_out_weighs_nothing(r1):
    # _resolve skips the farther column of a frame's 2 x 2 points where _one_column says so: at
    # every place within their cell its weight must be 0, whatever turns or stretches the image;
    # and it must say so in the common case (the lattice as it was anchored, turned a little)
    import warp as wp

    from orbital_worlds.fast import reuse

    rng = np.random.default_rng(3)
    turn = np.concatenate([[0.0, 0.05], rng.uniform(-np.pi, np.pi, 400)])
    grow = np.concatenate([[[1.0, 1.0]] * 2, rng.uniform(0.5, 2.0, (400, 2))])
    rot = np.stack([np.cos(turn), -np.sin(turn), np.sin(turn), np.cos(turn)], 1).reshape(-1, 2, 2)
    m = rot @ (grow[:, :, None] * np.diag([reuse.SPAN, 1.0]))
    given = wp.array(m.astype(np.float32), dtype=wp.mat22, device="cpu")
    said = wp.zeros(len(m), dtype=wp.int32, device="cpu")

    @wp.kernel(module="unique")
    def ask(m: wp.array(dtype=wp.mat22), span: float, r1: float, out: wp.array(dtype=wp.int32)):
        out[wp.tid()] = reuse._one_column(m[wp.tid()], span, r1)

    wp.launch(ask, len(m), inputs=[given, float(reuse.SPAN), r1, said], device="cpu")
    said = said.numpy() == 1
    f = np.linspace(0.0, 1.0, 101)[:-1]
    fx, fy = np.meshgrid(f, f)
    dx = np.where(fx > 0.5, 0.0, 1.0) - fx  # the farther column
    for oy in (0, 1):
        reach = np.abs(m[:, :1, :1] * dx + m[:, :1, 1:] * (oy - fy)).min((1, 2))
        assert (reach[said] >= r1 - 1e-6).all()
    assert said[:2].all() and 40 < said.sum() < 400


@pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang")
def test_the_same_move_is_no_cut_in_a_larger_image():
    # the move that cuts and the lattice's margin are the image's, not a number of pixels: the
    # same camera at 4K moves twice the pixels of 1080p (each frame of a tenth of a second was a
    # cut there, production's render whole). Up to 1920 x 1080 they are the constants
    from orbital_worlds.fast import reuse

    def seen(w, h, step):
        a, b = (reuse.camera_of(Camera.over(20.0, 10.0 + s, 420e3, 20.1, 13.0 + s, w, h, 40.0),
                                1.00336) for s in (0.0, step))  # fmt: skip
        return (reuse.jump_px(a, b, w, h) / reuse._size_of(reuse.JUMP_PX, w, h),
                reuse.off_lattice(a, b, w, h))  # fmt: skip

    for step in (0.005, 0.02, 0.5, 2.0):
        move, off = seen(1920, 1080, step)
        for w, h in ((2560, 1440), (3840, 2160)):
            got = seen(w, h, step)
            assert got[0] == pytest.approx(move, rel=0.02) and abs(got[1] - off) < 0.01
    for w, h in ((192, 108), (1280, 720), (1920, 1080)):
        assert reuse._size_of(reuse.JUMP_PX, w, h) == reuse.JUMP_PX
        assert reuse._pad(w, h) == reuse.PAD
    assert reuse._pad(3840, 2160) == 2 * reuse.PAD
    assert reuse._pad(1080, 1920) % reuse.SPAN == 0 and reuse._pad(1080, 1920) > reuse.PAD
