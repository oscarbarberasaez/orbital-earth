"""Several cameras of one scene drawn by one renderer (EarthRenderer.for_camera): the renderer's
own camera draws the same frames as alone, to the bit, and so do cameras that see other ground; a
camera that sees the same ground takes the others' samples and traces a fraction of its rays, its
error by production's still under it; the samples of the step before are never lent while the hour
stands still; a fill holds while other cameras are drawn; the patch chosen, its box around all the
cameras it serves, assembled once by a prefetch too; what a camera let go held goes back; the
server's sequences, a camera each while they come in turn and one for all as they follow."""

import types
import weakref
from datetime import timedelta

import numpy as np
import pytest
import torch

from orbital_worlds import Camera, EarthRenderer
from orbital_worlds.frames import as_utc
from test_reuse import HAS_WARP, WARP_DEVICES, WHEN, H, W, _cameras, _renderer, _sequence

pytestmark = pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang")
N = 44  # (the ring built in 16 frames, then renewed by most of its 32 classes)
LAST = range(N - 6, N)


@pytest.fixture(autouse=True)
def samples_alone(monkeypatch):
    """What the cameras share through their samples: none drawn from another's image, which would
    come first (tests/test_turn.py)."""
    from orbital_worlds.fast.turn import Turns

    monkeypatch.setattr(Turns, "serves", lambda self: False)


def _beside(camera, metres=1.0, roll_deg=0.0, zoom=1.0):
    """The same camera moved along its rows, rolled, with another focal length."""
    r = np.radians(roll_deg)
    roll = np.array([[np.cos(r), -np.sin(r), 0.0], [np.sin(r), np.cos(r), 0.0], [0.0, 0.0, 1.0]])
    rotation = np.asarray(camera.rotation)
    k = np.array(camera.K, float)
    k[[0, 1], [0, 1]] *= zoom
    return Camera(np.asarray(camera.position) + metres * rotation[:, 0], rotation @ roll, k,
                  camera.width, camera.height, camera.frame)  # fmt: skip


def _in_turn(first, second, device, reanchor="spread"):
    """Both courses drawn in turn by one renderer: their frames and the second's renderer."""
    r = _renderer("world", reanchor, device=device)
    other = r.for_camera("other")
    assert r.for_camera("other") is other and other.for_camera("other") is other
    out = [[], []]
    for a, b in zip(first, second, strict=True):
        out[0].append(r.render(a, WHEN, 2, as_tensor=True).clone())
        out[1].append(other.render(b, WHEN, 2, as_tensor=True).clone())
    return out, other


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_cameras_that_see_the_same_ground_share_its_samples(device, monkeypatch):
    from orbital_worlds.fast import reuse

    first = _cameras(n=N)
    alone = _sequence(_renderer("world", device=device), first)
    production, exact = _renderer(device=device), _renderer(device=device)
    traced = []
    finish = reuse._View.finish

    def counted(view):
        finish(view)
        ground = view.earth & (view.ring.mu.view(view.earth.shape) >= 0.04)
        if view.theirs is not None:
            traced.append(1.0 - float((view.theirs & ground).sum() / ground.sum()))

    monkeypatch.setattr(reuse._View, "finish", counted)
    for look, most in (({}, 0.2), ({"roll_deg": 40.0}, 0.45), ({"zoom": 0.85}, 0.5)):
        second = [_beside(c, **look) for c in first]
        traced.clear()
        (a, b), other = _in_turn(first, second, device)
        assert all(torch.equal(x, y) for x, y in zip(a, alone, strict=True))
        assert other.reuse.borrowed == N - 15  # (every frame both serve from their rings)
        assert max(traced[-6:]) < most, traced
        error = {"shared": [], "production": []}
        for i in LAST:
            ref = exact.render(second[i], WHEN, 8, as_tensor=True)
            got = {"shared": b[i], "production": production.render(second[i], WHEN, 2,
                                                                   as_tensor=True)}  # fmt: skip
            for k, x in got.items():
                error[k].append(float((x - ref).abs().mean() / ref.mean()))
        shared, prod = (np.mean(error[k]) for k in ("shared", "production"))
        assert shared < 0.75 * prod, (look, shared, prod)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_a_guest_has_no_samples_of_its_own_and_leaves_without_a_slow_frame(device, monkeypatch):
    """A camera whose ground another sees keeps no ring; as it turns away it draws on from what
    the other holds while its own is built, two classes a frame, and is as good as production's
    all the way; back on the ground it left, a guest again."""
    from orbital_worlds.fast import reuse

    classes, sample = [0], reuse._View.sample

    def counted(view):
        classes[0] += 1
        sample(view)

    monkeypatch.setattr(reuse._View, "sample", counted)
    turns = [0.0] * 4 + [4.0 * i for i in range(12)] + [44.0] * 12 + [0.0] * 3
    first = _cameras(n=len(turns))
    second = [_beside(c, roll_deg=a) for c, a in zip(first, turns, strict=True)]
    r, exact, production = (_renderer(k, "whole", device=device) for k in ("world", "none", "none"))
    other, third = r.for_camera("other"), r.for_camera("third")
    guest, error = [], []
    for i, (a, b) in enumerate(zip(first, second, strict=True)):
        r.render(a, WHEN, 2, as_tensor=True)
        classes[0] = 0
        image = other.render(b, WHEN, 2, as_tensor=True)
        assert classes[0] <= reuse.SPREAD, (i, classes)
        guest.append(other.reuse.guest)
        assert guest[-1] == (other.reuse.ring is None)
        third.render(_beside(a, -1.0), WHEN, 2, as_tensor=True)
        assert third.reuse.guest and len(third.reuse.lent) == 1  # (one holds it all)
        if i in (3, 14, 20, 27, 30):
            ref = exact.render(b, WHEN, 8, as_tensor=True)
            made = production.render(b, WHEN, 2, as_tensor=True)
            error.append(float((image - ref).abs().mean() / (made - ref).abs().mean()))
    assert guest[0] and guest[3] and not guest[26] and guest[-1], guest
    assert max(error) < 1.0, error


def _drawn(monkeypatch):
    """draw(renderer, camera, when): how the frame was made, "guest", "ring" or "production", and
    the classes rendered for it."""
    from orbital_worlds.fast import reuse

    classes, sample = [0], reuse._View.sample

    def counted(view):
        classes[0] += 1
        sample(view)

    monkeypatch.setattr(reuse._View, "sample", counted)

    def draw(r, camera, when=WHEN):
        classes[0], before = 0, r.reuse.frames
        r.render(camera, when, 2, as_tensor=True)
        kind = "guest" if r.reuse.guest or r.reuse.ring is None else "ring"
        return ("production" if r.reuse.frames == before else kind), classes[0]

    return draw


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reanchor", ["spread", "whole"])
def test_a_camera_drawn_more_often_than_its_host_keeps_its_own_samples(device, reanchor,
                                                                       monkeypatch):  # fmt: skip
    draw = _drawn(monkeypatch)
    r = _renderer("world", reanchor, device=device)
    other, made = r.for_camera("other"), []
    for i, c in enumerate(_cameras(n=40)):
        when = as_utc(WHEN) + timedelta(seconds=0.1 * i)
        if i % 2 == 0:
            draw(r, c, when)
        made.append(draw(other, _beside(c), when))
    assert set(made[16:]) == {("ring", 1)}, made


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_a_guest_at_the_edge_of_what_its_host_can_hold_settles(device, monkeypatch):
    """A longer lens that turns to and fro, its pixels on the host's about as fine as shared at
    most: once it has left, it does so for good, with no slow frame."""
    draw = _drawn(monkeypatch)
    r = _renderer("world", "whole", device=device)
    other, made = r.for_camera("other"), []
    for i, c in enumerate(_cameras(n=48)):
        draw(r, c)
        a = np.radians(4.0 * np.sin(i * 2 * np.pi / 24))
        turn = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0],
                         [-np.sin(a), 0.0, np.cos(a)]])  # fmt: skip
        k = np.array([[1.335 * c.K[0][0], 0.0, 48.0], [0.0, 1.335 * c.K[1][1], 24.0],
                      [0.0, 0.0, 1.0]])  # fmt: skip
        made.append(draw(other, Camera(c.position, np.asarray(c.rotation) @ turn, k, 96, 48,
                                       c.frame)))  # fmt: skip
    assert made[0] == ("guest", 0) and max(n for _, n in made) == 2, made
    assert set(made[-24:]) == {("ring", 1)}, made


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_a_guest_is_left_by_its_host(device, monkeypatch):
    """Its host let go: production's render for a frame, then a ring of its own."""
    draw = _drawn(monkeypatch)
    r = _renderer("world", "whole", device=device)
    host, other, made = r.for_camera("host"), r.for_camera("other"), []
    for i, c in enumerate(_cameras(n=8)):
        if i < 4:
            draw(host, c)
        elif i == 4:
            assert r.drop_camera("host")
        made.append(draw(other, _beside(c)))
    assert made == [("guest", 0)] * 4 + [("production", 0), ("ring", 32)] + [("ring", 1)] * 2


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_a_guests_fill_is_the_frame_drawn_at_once(device):
    hidden = torch.zeros((H, W), dtype=torch.bool, device=device)
    hidden[10:70, 60:130] = True  # (across the limb)
    need = hidden.clone()
    need[:, 100:] = False
    out = []
    for parts in ([hidden], [need, hidden & ~need], None):
        r = _renderer("world", "whole", device=device)
        other = r.for_camera("other")
        for c in _cameras(n=3):
            r.render(c, WHEN, 2, as_tensor=True)
            b = _beside(c, roll_deg=3.0)
            if parts is None:
                image = other.render(b, WHEN, 2, as_tensor=True)
                continue
            image, later = other.render_behind(b, WHEN, hidden, 2)
            assert other.reuse.guest and not image[hidden].any()
            assert all(later(p) for p in parts)
        out.append(image)
    assert torch.equal(out[0], out[2]) and torch.equal(out[1], out[2])


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_a_guest_leaves_a_host_whose_target_hides_its_ground(device):
    """What a vehicle hides from the host has no samples: too much of it, and the camera keeps
    its own."""
    r = _renderer("world", "whole", device=device)
    other = r.for_camera("other")
    hidden = torch.zeros((H, W), dtype=torch.bool, device=device)
    hidden[50:] = True
    guest = []
    for c in _cameras(n=30):
        r.render_behind(c, WHEN, hidden, 2)
        other.render(_beside(c), WHEN, 2, as_tensor=True)
        guest.append(other.reuse.guest)
    assert guest[0] and guest[4] and not any(guest[22:]), guest


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_a_guest_stays_one_through_a_cut_of_its_host(device):
    r = _renderer("world", "whole", device=device)
    other = r.for_camera("other")
    for i, c in enumerate(_cameras(n=8, jump_at=4)):
        r.render(c, WHEN, 2, as_tensor=True)
        made = other.render(_beside(c), WHEN, 2, as_tensor=True)
        assert made.isfinite().all() and other.reuse.guest and other.reuse.ring is None, i
    assert r.reuse.cuts == 1 and other.reuse.borrowed == 7


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("reanchor", ["spread", "whole"])
def test_cameras_that_see_other_ground_draw_what_they_draw_alone(device, reanchor):
    first = _cameras(n=24)
    second = [_beside(c, roll_deg=180.0) for c in _cameras(n=24, jump_at=0, jump_deg=-90.0)]
    alone = [_sequence(_renderer("world", reanchor, device=device), c) for c in (first, second)]
    got, other = _in_turn(first, second, device, reanchor)
    for mine, theirs in zip(alone, got, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(mine, theirs, strict=True))
    assert other.reuse.borrowed == 0 and other.reuse.cuts == 0 and other.base.reuse.cuts == 0


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_a_fill_holds_while_other_cameras_are_drawn(device):
    """The pixels a target hid drawn after another camera's frame: as if drawn at once."""
    cams = _cameras(n=20)
    hidden = torch.zeros((H, W), dtype=torch.bool, device=device)
    hidden[40:70, 80:120] = True

    def run(between):
        r = _renderer("world", device=device)
        other = r.for_camera("other")
        for c in cams[:-1]:
            r.render(c, WHEN, 2, as_tensor=True)
        image, later = r.render_behind(cams[-1], WHEN, hidden, 2)
        if between:
            other.render(_beside(cams[-1], roll_deg=90.0), WHEN, 2, as_tensor=True)
        assert later(hidden.clone()) is True
        return image

    assert torch.equal(run(False), run(True))


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_a_camera_let_go_leaves_the_others_as_they_were(device):
    cams = _cameras(n=30)
    alone = _sequence(_renderer("world", device=device), cams)
    r = _renderer("world", device=device)
    for i, c in enumerate(cams):
        assert torch.equal(r.render(c, WHEN, 2, as_tensor=True), alone[i])
        if i < 25:
            r.for_camera("other").render(_beside(c), WHEN, 2, as_tensor=True)
        elif i == 25:
            assert r.drop_camera("other") and not r.cameras and not r.drop_camera("other")


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_borrowed_samples_follow_the_light_as_their_owners_do(device, monkeypatch):
    """The hour moving 0.4 s a frame under a low Sun: what a camera takes from another at its very
    place is what that one draws (its samples as old)."""
    from orbital_worlds.fast import reuse

    masks = []
    finish = reuse._View.finish

    def kept(view):
        finish(view)
        masks.append(None if view.theirs is None else view.theirs.clone())

    monkeypatch.setattr(reuse._View, "finish", kept)
    r = _renderer("world", device=device)
    other, off = r.for_camera("other"), []
    for i, c in enumerate(_cameras(n=N)):
        when = as_utc("2026-09-22T15:00:00Z") + timedelta(seconds=0.4 * i)
        masks[:] = [None]  # (no view while production serves the first frames)
        a = r.render(c, when, 2, as_tensor=True).clone()
        b = other.render(c, when, 2, as_tensor=True)
        if masks[-1] is not None:
            taken = masks[-1].bool().view(H, W)
            assert taken.float().mean() > 0.3
            off.append(float((a - b).abs()[taken].mean() / a[taken].mean()))
    assert len(off) > 20 and max(off[-10:]) < 1e-4, off


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_a_camera_let_go_is_freed_and_the_quality_is_every_cameras(device):
    r = _renderer("world", device=device)
    r.for_camera("other").render(_cameras(n=1)[0], WHEN, 2, as_tensor=True)
    r.quality = "exact"
    assert r.for_camera("other").quality == "exact" == r.for_camera("other")._fast.quality
    r.for_camera("other").quality = "realtime"
    assert r.quality == "realtime" == r._fast.quality
    held = weakref.ref(r.for_camera("other"))
    assert r.drop_camera("other") and held() is None and not r.rings


# --- the patch --------------------------------------------------------------------------------


def _scene(events, memory=True):
    """A renderer of tiles without its loading: 31.5 deg boxes in blocks of 4.5 deg."""
    r = EarthRenderer.__new__(EarthRenderer)
    r.tiled = types.SimpleNamespace(block_deg=4.5, rows=40, block_px=1024, margin_deg=0.0)
    r.tiled_deg, r.device, r.handover = 31.5, torch.device("cpu"), None
    r.patch = r.tiled_box = r.tiled_pending = r.tiled_worker = r._fast = r.reuse = None
    r.cameras, r.drawn, r._need, r.rings, r.round = {}, 0, None, {}, (0, None, set())
    r._seen, r._auto_next, r.focus_rad = [], None, None
    return r


def test_the_patch_is_shared_where_one_box_holds_all_the_cameras_ground():
    r = _scene([])
    a, b, c = (r.for_camera(k) for k in "abc")
    wide, near, far = (0.0, 18.0, 0.0, 30.0), (6.0, 20.0, 3.0, 27.0), (-40.0, -26.0, 10.0, 34.0)

    def drawn(view, need):  # (what _tiled_patch does before it assembles)
        r.drawn += 1
        view._need = (need, r.drawn)
        view._choose_patch(need)
        if not view._covers(view.tiled_box, need):
            view.tiled_box = view._tiled_box_for(need)

    for _ in range(3):
        for view, need in ((r, wide), (a, near), (b, far), (c, far)):
            drawn(view, need)
            assert view._covers(view.tiled_box, need)
    assert a.holder is r and b.holder is b and c.holder is b  # (two patches for four cameras)
    boxes = r.tiled_box, b.tiled_box
    for view, need in ((r, wide), (a, near), (b, far), (c, far)):
        drawn(view, need)
    assert (r.tiled_box, b.tiled_box) == boxes  # (none assembled again)
    assert b.tiled_box[1] - b.tiled_box[0] < 31.5  # (a camera's own: no larger than it takes)
    assert not r.drop_camera("b") and r.drop_camera("c") and r.drop_camera("b")


def _tiles(monkeypatch, handover="prefetch"):
    """_scene with patches of nothing, `made` their boxes; a camera is the need of its view."""
    r = _scene([])
    r.handover, r.made, r.patch_hooks = handover, [], []

    def patch_for(*box, background=False):
        r.made.append(box)
        return types.SimpleNamespace(focus=None)

    r.tiled.patch_for = lambda a, b, c, d, background=False: patch_for(a, b, c, d)
    monkeypatch.setattr(EarthRenderer, "_tiled_need", lambda self, view, camera: camera)
    monkeypatch.setattr(EarthRenderer, "view", lambda self, camera, *_, **__: {})
    return r


NEAR, FAR = (0.0, 18.0, 0.0, 30.0), (-40.0, -26.0, 10.0, 34.0)


def test_a_prefetch_for_a_camera_that_looks_elsewhere_is_the_patch_it_draws(monkeypatch):
    r = _tiles(monkeypatch)
    r._tiled_patch(None, NEAR)
    far = r.for_camera("far")
    far.prefetch(FAR, WHEN)
    assert r.tiled_pending is None and far.tiled_pending is not None and far.holder is far
    far._tiled_patch(None, FAR)
    r._tiled_patch(None, NEAR)
    assert len(r.made) == 2 and far.tiled_pending is None
    assert far._covers(far.tiled_box, FAR) and r._covers(r.tiled_box, NEAR)


def test_a_single_patch_is_one_with_several_cameras_too(monkeypatch):
    r = _tiles(monkeypatch, "single")
    far = r.for_camera("far")
    for _ in range(2):
        r._tiled_patch(None, NEAR)
        far._tiled_patch(None, FAR)
        assert far.holder is r and far.patch is r.patch
    assert len(r.made) == 4


# --- the server -------------------------------------------------------------------------------


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_servers_sequences_are_a_camera_each(device):
    """Two sequences in turn, their Earths sent ahead together: the first's frames are its own
    alone, to the bit; the second's borrow; a sequence that ends leaves its camera to a new one."""
    from orbital_worlds.server import TURN_ROUNDS, Session

    first = _cameras(n=24)
    looks = {"a": first, "b": [_beside(c) for c in first]}

    def request(name, i):
        c = looks[name][i]
        m = np.eye(4)
        m[:3, :3] = np.asarray(c.rotation) @ np.diag([1.0, -1.0, -1.0])
        m[:3, 3] = c.position
        return {"camera": {"world_from_camera": m.tolist(), "K": np.asarray(c.K).tolist(),
                           "width": W, "height": H, "world_to_ecef": np.eye(4).tolist()},
                "utc": WHEN, "scale": 1.0, "supersample": 2, "sequence": name,
                "dt": 0.1 if i else 0.0, "id": f"{name}{i}"}  # fmt: skip

    def run(names):
        s, out = Session(_renderer("world", device=device)), {k: [] for k in names}
        for i in range(len(first)):
            for k in names:
                s.earth(request(k, i))
            for k in names:
                answer, rgb = s.compose({**request(k, i), "earth": f"{k}{i}", "bbox": [0, 0, 0, 0],
                                         "reply": "raw"}, None)  # fmt: skip
                assert answer["earth_reused"]
                out[k].append(np.array(rgb))
        return s, out

    _, alone = run("a")
    s, both = run("ab")
    assert all(np.array_equal(x, y) for x, y in zip(alone["a"], both["a"], strict=True))
    base, view = s.views["a"][0], s.views["b"][0]
    assert base is s.renderer and view.base is base and view.reuse.borrowed == len(first) - 15
    assert base.reuse.cuts == view.reuse.cuts == 0
    looks["c"] = looks["b"]
    for i in range(TURN_ROUNDS * 3 + 1):  # ("b" ends)
        s.earth(request("a", i % len(first)))
    s.earth(request("c", 0))
    assert s.views["c"][0] is view and "b" not in s.views and len(base.cameras) == 1


def _asked(names):
    """A session's cameras for requests of these sequences: (the most at once, the last's)."""
    from orbital_worlds.server import Session

    class Renderer:
        device, camera_model = "cpu", types.SimpleNamespace(k=(1.0, 1.0, 1.0))
        _fast = object()

        def __init__(self):
            self.cameras = {}

        def for_camera(self, name):
            return self.cameras.setdefault(name, types.SimpleNamespace(name=name))

        def drop_camera(self, name):
            return self.cameras.pop(name, None) is not None

    session, most, got = Session(Renderer()), 0, []
    for name in names:
        got.append(session.view_of({"sequence": name}))
        most = max(most, 1 + len(session.renderer.cameras))
    return most, got, session


@pytest.mark.parametrize("length", [1, 4, 8, 12, 60])
def test_clips_that_follow_one_another_are_one_camera(length):
    most, got, session = _asked([f"clip{i // length}" for i in range(1500)])
    assert most == 1 and all(v is session.renderer for v in got)
    assert len(session.views) == 1 and len(session.lost) <= 32


def test_sequences_in_turn_are_a_camera_each_up_to_a_limit():
    from orbital_worlds.server import CAMERAS_MAX, IDLE_REQUESTS

    for n in (2, 3, CAMERAS_MAX):
        most, got, _ = _asked([f"{i % n}" for i in range(20 * n)])
        assert most == n and len({id(v) for v in got[-n:]}) == n
        assert all(a is b for a, b in zip(got[2 * n : -n], got[3 * n :], strict=True))
    assert _asked([f"{i % 30}" for i in range(600)])[0] <= CAMERAS_MAX
    # clips of three cameras under new names: the same three; once one is left, the others go
    clips = [f"{k}/{i % 3}" for k in range(20) for i in range(60)]
    most, _, session = _asked([*clips, *["last"] * (IDLE_REQUESTS + 5)])
    assert most == 3 and len(session.views) <= 2 and len(session.renderer.cameras) <= 1
