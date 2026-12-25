"""A camera's Earth taken from the image another one drew for the same step (fast.turn): no rays
where the other holds the view, its own where it does not; the error of the image it is taken from
between cameras that look the same way, under production's between cameras turned to each other; the
first camera's frames as alone; and its own rays where the image would not hold."""

from datetime import timedelta
from functools import wraps

import numpy as np
import pytest
import torch

from orbital_worlds import Camera, CameraModel
from orbital_worlds.frames import as_utc
from test_cameras import _beside
from test_reuse import HAS_WARP, WARP_DEVICES, WHEN, H, W, _bands, _cameras, _renderer

pytestmark = pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang")


@pytest.fixture
def rays(monkeypatch):
    """The renders of the warp backend, one by one: the rays' share of the image."""
    from orbital_worlds.fast.renderer import FastRenderer

    made, render = [], FastRenderer.render

    def counted(self, camera, *args, hidden=None, trace=True, **kw):
        if trace:
            made.append(1.0 if hidden is None else float((hidden == 0).float().mean()))
        out = render(self, camera, *args, hidden=hidden, trace=trace, **kw)
        if not trace:  # (the setup alone: the rays are the fill's)
            fill = self._fill

            @wraps(fill)
            def filled(need, *a, **k):
                made.append(float((need != 0).float().mean()))
                return fill(need, *a, **k)

            self._fill = filled
        return out

    monkeypatch.setattr(FastRenderer, "render", counted)
    return made


def _wider(camera, zoom=0.93):
    """The same view, a little wider: it holds that of a camera slightly turned."""
    k = np.array(camera.K, float)
    k[[0, 1], [0, 1]] *= zoom
    return Camera(camera.position, camera.rotation, k, W, H, camera.frame)


def _error(image, camera, device, bands=False):
    ref = _renderer(device=device).render(camera, WHEN, 8, as_tensor=True)
    off = (image - ref).abs().mean(-1).cpu() / float(ref.mean())
    if bands:
        return {k: float(off[m].mean()) for k, m in _bands(camera).items() if k != "space"}
    return float(off.mean())


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reuse, ss, frames", [("none", 1, 2), ("none", 2, 2), ("world", 2, 18)])
def test_a_camera_that_looks_the_same_way_has_no_rays(device, reuse, ss, frames, rays):
    r, alone = (_renderer(reuse, "whole", device=device) for _ in range(2))
    other = r.for_camera("other")
    for c in _cameras(n=frames):
        first = r.render(c, WHEN, ss, as_tensor=True)
        kept = first.clone()
        first.zero_()  # (the caller's: it may draw over it)
        rays.clear()
        second = other.render(_beside(c), WHEN, ss, as_tensor=True)
        assert not rays
        assert torch.equal(kept, alone.render(c, WHEN, ss, as_tensor=True))
    assert _error(second, _beside(c), device) < 1.02 * _error(kept, c, device)
    if reuse == "world":
        assert other.reuse.guest and other.reuse.ring is None


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_cameras_turned_to_each_other(device, rays):
    """One ray a pixel: the image turned, as good as the camera's own. More of them: its own."""
    c = _cameras(n=1)[0]
    turned = _beside(c, roll_deg=5.0)
    for ss in (1, 2):
        r = _renderer(device=device)
        other = r.for_camera("other")
        r.render(c, WHEN, ss, as_tensor=True)
        rays.clear()
        got = other.render(turned, WHEN, ss, as_tensor=True)
        own = _renderer(device=device).render(turned, WHEN, ss, as_tensor=True)
        if ss == 1:  # (the corners alone)
            assert 0.0 < rays[0] < 0.1
            assert _error(got, turned, device) < 1.05 * _error(own, turned, device)
        else:
            assert rays[0] == 1.0 and torch.equal(got, own)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_reuses_cameras_turned_to_each_other(device, rays):
    """The ground from the samples they share, the rest from the image turned: no rays where that
    holds the view, only what lacks where it does not; the error under production's."""
    for held in (True, False):
        r = _renderer("world", "whole", device=device)
        other = r.for_camera("other")
        for c in _cameras(n=18):
            turned = _beside(c, roll_deg=1.0)
            r.render(_wider(c) if held else c, WHEN, 2, as_tensor=True)
            rays.clear()
            got = other.render(turned, WHEN, 2, as_tensor=True)
            assert sum(rays) == 0.0 if held else 0.0 < sum(rays) < 0.05, rays
            assert other.reuse.guest and other.reuse.ring is None
        mine = _error(got, turned, device, bands=True)
        production = _renderer(device=device).render(turned, WHEN, 2, as_tensor=True)
        its = _error(production, turned, device, bands=True)
        assert all(mine[k] < 0.9 * its[k] for k in its), (mine, its)
        assert mine["ground"] < 0.5 * its["ground"], (mine, its)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_few_pixels_that_lack_are_drawn_by_their_list(device, monkeypatch):
    """Not as a frame with the others hidden, whose adaptive supersampling looks at all of it (17
    ms for 1 % of a 1080p image): the pixels of the frame without it, to the bit."""
    from orbital_worlds.fast.renderer import FastRenderer
    from orbital_worlds.fast.turn import Turns

    c = _cameras(n=1)[0]
    whole = _renderer(device=device)
    whole._fast.options.adaptive = False
    ref = whole.render(c, WHEN, 2, as_tensor=True)
    monkeypatch.setattr(FastRenderer, "_adaptive", None)  # (not called)
    r = _renderer("world", "whole", device=device)
    got = torch.ones((H, W), dtype=torch.uint8, device=device)
    got[:, :5] = got[30:32, 60:90] = 0
    hidden = torch.zeros((H, W), dtype=torch.bool, device=device)
    hidden[31, 60:90] = True
    out = torch.full((H, W, 3), -1.0, device=device)
    image, later = Turns.rest(r, c, WHEN, 2, True, hidden, out, got.view(-1))
    lacks = got == 0
    assert torch.equal(image[lacks & ~hidden], ref[lacks & ~hidden])
    assert bool((image[~lacks | hidden] == -1.0).all())
    assert later(hidden) and torch.equal(image[lacks], ref[lacks])


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reuse", ["none", "world"])
def test_what_a_vehicle_hides_from_the_other_camera(device, reuse, rays):
    """Its own rays there the first time; then the other draws it too, and none."""
    hidden = torch.zeros((H, W), dtype=torch.bool, device=device)
    hidden[40:80, 50:120] = True
    r = _renderer(reuse, "whole", device=device)
    other = r.for_camera("other")
    alone = _renderer(reuse, "whole", device=device)
    for i, c in enumerate(_cameras(n=3)):
        first, later = r.render_behind(c, WHEN, hidden, 2)
        assert (later is None) == bool(i) and bool(first[hidden].any()) == bool(i)
        if i == 0:
            alone.render_behind(c, WHEN, hidden, 2)
        else:  # (its own history goes on)
            assert torch.equal(first, alone.render(c, WHEN, 2, as_tensor=True))
        rays.clear()
        second = other.render(_beside(c), WHEN, 2, as_tensor=True)
        share = float(hidden.float().mean())
        assert share <= sum(rays) < 1.4 * share if i == 0 else not rays, rays
        own = _renderer(device=device).render(_beside(c), WHEN, 2, as_tensor=True)
        assert (second - own).abs().mean() < 0.1 * own.mean()


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reuse", ["none", "world"])
def test_the_fill_is_the_frame_drawn_at_once(device, reuse):
    """The pixels that lack and are hidden from this camera are drawn when they are asked for."""
    theirs, mine = (torch.zeros((H, W), dtype=torch.bool, device=device) for _ in range(2))
    theirs[40:80, 50:120] = mine[30:70, 80:150] = True
    c = _cameras(n=1)[0]
    images = []
    for parts in (None, [mine], [mine & (torch.arange(W, device=device) < 100), mine]):
        r = _renderer(reuse, "whole", device=device)
        r.render_behind(c, WHEN, theirs, 2)
        other = r.for_camera("other")
        if parts is None:
            images.append(other.render(_beside(c), WHEN, 2, as_tensor=True))
            continue
        image, later = other.render_behind(_beside(c), WHEN, mine, 2)
        assert not image[mine & theirs].any()
        assert all(later(p) for p in parts)
        images.append(image)
    assert torch.equal(images[0], images[1]) and torch.equal(images[0], images[2])


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_where_the_image_would_not_hold_the_camera_draws_its_own(device, rays):
    c = _cameras(n=1)[0]
    far = _beside(c, metres=20e3)  # (its clouds elsewhere)
    fine = _beside(c, zoom=1.3)  # (its pixels finer)
    aside = _cameras(n=1, jump_at=0, jump_deg=30.0)[0]  # (its ground another)
    later = as_utc(WHEN) + timedelta(seconds=1)
    cases = ((c, WHEN, 1), (far, WHEN, 1), (fine, WHEN, 1), (aside, WHEN, 1), (c, later, 1),
             (c, WHEN, 2))  # fmt: skip
    for i, (camera, when, ss) in enumerate(cases):
        r = _renderer(device=device)
        other = r.for_camera("other")
        r.render(c, WHEN, 1, as_tensor=True)
        rays.clear()
        got = other.render(camera, when, ss, as_tensor=True)
        if i == 0:  # (the one it holds)
            assert not rays
            continue
        assert rays == [1.0]
        own = _renderer(device=device).render(camera, when, ss, as_tensor=True)
        assert torch.equal(got, own)


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reuse", ["none", "world"])
def test_three_cameras_turned_to_each_other(device, reuse, rays):
    """Images of several to choose from: the one that holds the most, then what others add."""
    ss = 1 if reuse == "none" else 2
    r = _renderer(reuse, "whole", device=device)
    others = [r.for_camera(name) for name in "bcd"]
    for c in _cameras(n=2):
        r.render(c, WHEN, ss, as_tensor=True)
        for i, v in enumerate(others):
            camera = _beside(c, metres=i, roll_deg=2.0 - i)
            rays.clear()
            got = v.render(camera, WHEN, ss, as_tensor=True)
            assert sum(rays) < 0.1
            assert _error(got, camera, device) < 0.1


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_callers_mask_is_its_own(device):
    """One buffer for the masks of all the cameras, drawn over before the next one."""
    c = _cameras(n=1)[0]
    mask = torch.zeros((H, W), dtype=torch.uint8, device=device)
    mask[40:80, 50:120] = 1
    r = _renderer(device=device)
    other = r.for_camera("other")
    r.render_behind(c, WHEN, mask, 2)
    mask.zero_()
    got = other.render(_beside(c), WHEN, 2, as_tensor=True)
    own = _renderer(device=device).render(_beside(c), WHEN, 2, as_tensor=True)
    assert (got - own).abs().mean() < 0.1 * own.mean()
    with pytest.raises(ValueError, match="hidden"):
        r.render_behind(c, WHEN, mask[1:], 2)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_no_image_of_another_instant_or_camera_model(device):
    """In chunks the images are not looked at (they are the last whole frame's); a camera with units
    of its own has its own rays, and its own samples."""
    c = _cameras(n=1)[0]
    night = as_utc(WHEN) + timedelta(hours=5)
    r, apart = (_renderer("world", "whole", device=device) for _ in range(2))
    apart.turns.on = False
    pairs = [(v, v.for_camera("other")) for v in (r, apart)]
    for when, chunk in ((WHEN, None), (night, 500000)):
        last = [[v.render(_beside(c, metres=i), when, 2, as_tensor=True, chunk=chunk)
                 for i, v in enumerate(pair)] for pair in pairs]  # fmt: skip
    assert torch.equal(last[0][1], last[1][1])
    for reuse in ("none", "world"):
        r = _renderer(reuse, "whole", device=device)
        other = r.for_camera("other")
        other.camera_model = CameraModel(k_rgb=tuple(2.0 * x for x in r.camera_model.k))
        first = r.render(c, WHEN, 2, as_tensor=True)
        second = other.render(_beside(c), WHEN, 2, as_tensor=True)
        assert float(second.mean() / first.mean()) == pytest.approx(2.0, rel=0.02)


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("grazing", [False, True])
def test_a_grazing_image_is_no_finer_than_one_ray(device, grazing, rays):
    r = _renderer(device=device)
    other = r.for_camera("other")
    c = _cameras(n=1)[0]
    image = r._render(c, WHEN, 1, as_tensor=True)
    r.turns.begin(r, WHEN, True)
    r.turns.keep(r, c, WHEN, 4, image, grazing=True)
    r.turns.begin(other, WHEN, True)
    assert (r.turns.take(other, _beside(c), WHEN, 4, grazing=grazing) is None) != grazing
    assert r.turns.take(other, _beside(c), WHEN, 1) is not None


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_samples_are_kept_when_the_cameras_change_places(device):
    r = _renderer("world", "whole", device=device)
    pair = [r, r.for_camera("other")]
    for i, c in enumerate(_cameras(n=16)):
        for k in (0, 1) if i % 2 else (1, 0):
            pair[k].render(_beside(c, metres=k), WHEN, 2, as_tensor=True)
    assert all(v.reuse.ring is not None and v.reuse.anchors <= 2 for v in pair)


def test_the_parallax_near_the_limb_and_over_it():
    """The sky over the air does not move with the camera; and the clouds at the limb, whose rays
    enter their shell hundreds of km before, bound how far apart the cameras may be."""
    from orbital_worlds.fast import turn

    o = np.array([turn.EARTH_RADIUS + 420e3, 0.0, 0.0])
    c = float(o @ o) - turn.EARTH_RADIUS**2
    dip = np.arccos(turn.EARTH_RADIUS / o[0])
    down = np.concatenate([np.linspace(-0.1, np.pi / 2, 2000), dip + np.linspace(-0.02, 0.02, 999)])
    near = turn._near(np.ones_like(down), o[0] * np.sin(down), c)
    assert near.max() == pytest.approx(1 / 420e3, rel=1e-3)
    assert (near[down <= 0.0] == 0).all() and near[down < dip].max() < 1.2 / np.sqrt(c)

    r = _renderer(device="cpu")
    other = r.for_camera("other")
    limb = o + 2.3e6 * np.array([-np.sin(dip), np.cos(dip), 0.0])
    camera = Camera.looking_at(o, limb, W, H, 10.0)
    f = camera.K[0, 0]
    top = turn.EARTH_RADIUS + turn.RELIEF_M  # the tangent ray's length to the clouds' shell
    enters = np.sqrt(c) - np.sqrt(top**2 - turn.EARTH_RADIUS**2)
    most = turn.PARALLAX_PX / f / (1 / enters - 1 / np.sqrt(c))
    for metres, held in ((0.9 * most, True), (1.3 * most, False)):
        r.turns.begin(r, WHEN, True)
        r.turns.keep(r, camera, WHEN, 1, torch.zeros((H, W, 3)))
        r.turns.begin(other, WHEN, True)
        taken = r.turns.take(other, _beside(camera, metres=metres), WHEN, 1)
        assert (taken is not None) == held, (metres, most)
