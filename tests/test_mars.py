"""Mars: its frames against JPL Horizons, its air against DISORT and a Monte Carlo of the sphere
(their numbers kept here), and its images on a small synthetic product, in the server too."""

import io
import json
import math

import numpy as np
import pytest

from orbital_earth import look
from orbital_earth.mars import atmosphere, frames, optics, photometry
from orbital_earth.moon import is_product
from orbital_earth.moon.product import build

UTC = "2026-12-23T12:00:00Z"
# JPL Horizons: the sub-solar point (west longitude, geodetic latitude, deg; of the light that
# arrives: the planet's a light time before), Ls (deg) and the distance to the Sun (AU)
HORIZONS = {
    "2018-07-01T00:00:00Z": (320.664122, -9.648842, 202.9075, 1.42198314),
    "2025-11-20T18:00:00Z": (146.556448, 2.111259, 175.0938, 1.47698889),
    "2026-12-23T12:00:00Z": (172.174562, 15.949502, 39.6787, 1.64119693),
    "2030-04-09T06:00:00Z": (8.785250, -18.294561, 313.1510, 1.44673970),
}


def unit(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


@pytest.mark.parametrize("when", HORIZONS)
def test_sun_matches_horizons(when):
    from datetime import timedelta

    from orbital_earth.frames import as_utc

    west, lat, ls, distance = HORIZONS[when]
    there = as_utc(when) - timedelta(seconds=distance * 499.004784)
    p = frames.sun_direction(there)
    # (the point whose geodetic normal looks at the Sun is not under it: 0.3 deg at most)
    sub = np.degrees(np.arctan2(p[2] / (1 - frames.E2), np.hypot(p[0], p[1])))
    lon = (-np.degrees(np.arctan2(p[1], p[0])) - west + 180) % 360 - 180
    assert abs(lon) < 0.03 and abs(sub - lat) < 0.02
    assert abs(frames.season(when) - ls) < 0.03
    assert frames.sun_irradiance(when) == pytest.approx(distance**-2, rel=2e-3)


def test_places_and_orbits():
    pole, equator = frames.geodetic_to_mars(90, 0), frames.geodetic_to_mars(0, 90)
    assert pole[2] == pytest.approx(frames.POLAR_RADIUS)
    assert equator == pytest.approx([0, frames.MARS_RADIUS, 0], abs=1e-6)
    assert frames.leo_equivalent(420e3) == pytest.approx(224e3, rel=0.01)
    state = frames.circular_orbit(UTC, 0.0, 20.0, 224e3, 60.0)
    r = frames.MARS_RADIUS + 224e3
    period = 2 * math.pi * math.sqrt(r**3 / frames.MARS_GM)
    assert 108 * 60 < period < 113 * 60
    p0, v0 = state(0.0)
    p1, _ = state(period)
    assert np.linalg.norm(p1) == pytest.approx(r)
    stage = frames.MarsStage.lvlh(p0, v0)
    assert isinstance(stage, frames.MarsStage)
    assert stage.axes @ stage.sun(UTC) == pytest.approx(frames.sun_direction(UTC))


def test_sunlight_at_the_edge_of_the_shadow():
    """Whole in the day, none in the umbra, and between them dimmed by the dust."""
    sun = frames.sun_direction(UTC)
    side = np.cross(sun, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    behind = lambda h: (frames.MARS_RADIUS + h) * side - 1.25e6 * sun  # noqa: E731
    assert atmosphere.sunlight(sun * 3.6e6, UTC) == pytest.approx(1.0)
    assert atmosphere.sunlight(-sun * 3.6e6, UTC) == pytest.approx(0.0)
    light = np.array([atmosphere.sunlight(behind(h), UTC) for h in np.arange(-10e3, 100e3, 5e3)])
    assert (np.diff(light, axis=0) > -1e-6).all() and light[0].max() == 0
    assert light[-1] == pytest.approx(1.0, abs=0.01)
    assert light[5, 1] < 0.2  # (at 15 km the dust still hides it)


def test_dust_profile():
    column, density = optics.profiles()
    zero = int(np.argmin(np.abs(optics.HEIGHTS)))
    assert column[:, zero] == pytest.approx(1.0, abs=0.01)
    assert (np.diff(column, axis=1) <= 1e-9).all() and density.min() > -1e-30
    # its top higher by the south's summer (Ball et al. 2021, eq. 4 at the equator: 60 +- 18 km)
    assert optics.dust_top(0.0, 248.0) == pytest.approx(78e3)
    assert optics.dust_top(0.0, 68.0) == pytest.approx(42e3)


def test_photometry():
    fit = photometry.gamma_fit()
    for f in (0.04, 0.1, 0.2, 0.4):
        g = np.polynomial.polynomial.polyval(math.sqrt(f), fit)
        assert float(photometry.factor(1 - g * g)) == pytest.approx(f, rel=0.03)
    assert 1.2 < photometry.hemisphere() < 1.5


@pytest.fixture(scope="session")
def field(tmp_path_factory):
    return optics.field(tmp_path_factory.getbasetemp())


def test_scattered_light_is_disorts(field):
    """The light on the ground (the scattered and the scaled beam) over pi: PythonicDISORT 2.0.3
    with 48 streams, for a plane atmosphere, omega and phase as here."""
    pytest.importorskip("PythonicDISORT")
    from PythonicDISORT import pydisort

    _, flux, _, _ = field
    t, p = optics.phase()
    legendre = np.polynomial.legendre.legvander(np.cos(t), 80)
    _, keep = optics.scaled()
    for tau in (0.5, 1.0):
        for m in (0.7, 1.0):  # (high Suns: the sphere's path is the plane's to 0.3 %)
            for c in range(3):
                chi = 0.5 * optics._integral(legendre * (p[:, c] * np.sin(t))[:, None], t, axis=0)
                depth = tau * optics.EXTINCTION[c]
                fluxes = pydisort(depth, optics.OMEGA[c], chi, m, math.pi, 0.0, 32, f_arr=chi[32])
                want = sum(fluxes[2](depth)) / math.pi
                a = list(optics.TAUS).index(tau)
                b = int(np.argmin(np.abs(optics.SUNS - m)))
                got = flux[a, b, c] + m * math.exp(-depth * keep[c] / m)
                assert got == pytest.approx(want, rel=0.01)


def test_the_antimeridian_is_closed():
    from orbital_earth.mars.sources import closed

    a = np.array([[10, 20, -32768], [10, 20, 40]], np.int16)
    assert closed(a).tolist() == [[10, 20, 15], [10, 20, 40]]


# --- a synthetic product --------------------------------------------------------------------------

FACTOR = 0.15


def make(out, relief, tau):
    build(out, relief, lambda lat, lon, level: 0 * lat + FACTOR,
          lambda lat, lon: np.ones((*lat.shape, 3)), rows=6, log=lambda *_: None, body="mars",
          radius=frames.MARS_RADIUS, step=1.0,
          meta={"maps": ["around", "dust"]}, colour_rows=90)  # fmt: skip
    np.savez(out / "around.npz", np.full((90, 180, 3), FACTOR, np.float32))
    np.savez(out / "dust.npz", ls=np.array([0.0, 180.0]),
             maps=np.full((2, 60, 120), tau / 2.6, np.float32))  # fmt: skip
    return out


@pytest.fixture(scope="session")
def smooth(tmp_path_factory):
    return make(tmp_path_factory.mktemp("mars"), lambda lat, lon, level: 0 * lat, 0.5)


def renderer_of(folder, device="cpu"):
    pytest.importorskip("warp")
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    from orbital_earth.mars.render import MarsRenderer
    from orbital_earth.radiometry import CameraModel

    return MarsRenderer(folder, device=device, camera_model=CameraModel(k_rgb=(1, 1, 1)))


@pytest.fixture(scope="module", params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def renderer(smooth, request):
    return renderer_of(smooth, request.param)


# A Monte Carlo of the spherical atmosphere (backwards, 16000 paths, errors of 0.5 - 2 %): a depth
# of 0.5, the dust's top at 60 km, no ice, from 224 km over the equator. The Sun's zenith angle and
# azimuth (0: ahead) at the ray's lowest point: the radiance in red and in blue
MONTE_CARLO = [
    (40, 90, 5, 0.2010, 0.1358), (40, 90, 15, 0.1849, 0.1243), (40, 90, 30, 0.0931, 0.0628),
    (75, 0, 5, 2.2882, 1.7094), (75, 0, 15, 2.3789, 1.7795), (75, 0, 30, 1.4083, 0.9903),
    (75, 180, 15, 0.1166, 0.0791), (75, 180, 30, 0.0582, 0.0423),
    (40, 90, None, 0.1528, 0.1257),
]  # fmt: skip


@pytest.mark.parametrize("case", MONTE_CARLO)
def test_limb_is_the_monte_carlos(renderer, case, monkeypatch):
    from orbital_earth.frames import Camera

    monkeypatch.setattr(atmosphere, "ice_map", lambda when: np.zeros((60, 120), np.float32))
    monkeypatch.setattr(atmosphere, "dust_tops",
                        lambda when: np.full(181, optics.TOPS[4]))  # fmt: skip
    renderer._hour = None
    zenith, azimuth, height, red, blue = case
    radius, origin = frames.MARS_RADIUS, np.array([frames.MARS_RADIUS + 224e3, 0, 0])
    a = 0.0 if height is None else math.asin((radius + 1e3 * height) / origin[0])
    d = np.array([-math.cos(a), math.sin(a), 0.0])
    low = origin - d * (origin @ d)
    up = low / np.linalg.norm(low) if height else np.array([1.0, 0, 0])
    ahead = d if height else np.array([0, 1.0, 0])
    z, b = math.radians(zenith), math.radians(azimuth)
    side = ahead * math.cos(b) + np.cross(up, ahead) * math.sin(b)
    sun = up * math.cos(z) + side * math.sin(z)
    # (the kernels' space is the stretched one, the Monte Carlo's a sphere)
    squash = np.array([1, 1, frames.STRETCH])
    axis = np.cross([0, 0, 1.0], d)
    m = np.stack([axis, np.cross(d, axis), d], 1) / squash[:, None]
    camera = Camera(origin, m, np.array([[4000, 0, 24.5], [0, 4000, 24.5], [0, 0, 1.0]]), 49, 49)
    sun = sun / squash
    out = renderer.render(camera, UTC, sun=sun / np.linalg.norm(sun))[24, 24]
    out = out / frames.sun_irradiance(UTC)
    renderer._hour = None
    assert (out[0], out[2]) == pytest.approx((red, blue), rel=0.085)


def view(lat, lon, altitude, to=None, width=96, height=64, fov=60.0):
    from orbital_earth.frames import Camera, enu_axes

    p = frames.geodetic_to_mars(lat, lon, altitude)
    q = frames.geodetic_to_mars(*(to or (lat, lon)))
    return Camera.looking_at(p, q, width, height, fov, up=p if to else enu_axes(lat, lon)[:, 1])


def test_the_horizon_is_the_ellipsoids(renderer):
    """The limb's angle under the horizontal over the equator and over the pole."""
    for lat, r in ((0.0, frames.MARS_RADIUS), (90.0, frames.POLAR_RADIUS)):
        p = frames.geodetic_to_mars(lat, 0.0, 224e3)
        up = p / np.linalg.norm(p)
        ahead = np.array([0.0, 1.0, 0.0])
        sun = up * 0.8 + ahead * 0.6
        # (the ellipse's radius of curvature across the pole is longer than its axis: exact)
        s = np.array([1, 1, frames.STRETCH])
        dip = lambda a: math.cos(a) * ahead - math.sin(a) * up  # noqa: E731, B023
        angles = np.linspace(0.2, 0.5, 30001)
        d = np.array([dip(a) for a in angles]) * s
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        q = p * s
        closest = np.sqrt(q @ q - (d @ q) ** 2)
        edge = angles[np.argmax(closest < frames.MARS_RADIUS)]
        from orbital_earth.frames import Camera

        cam = Camera.looking_at(p, p + 1e6 * dip(edge), 401, 401, 2.0, up=up)
        import warp as wp

        from orbital_earth.moon import kernels as k

        @wp.kernel
        def reach_k(s: k.Scene, view: k.View, rays: wp.array(dtype=wp.vec3),
                    out: wp.array(dtype=float)):  # fmt: skip
            i = wp.tid()
            out[i] = k.reach(s, view.origin, view.below, rays[i], view.pixel)

        o, rot = renderer._pose(cam, UTC)
        rays = np.stack([np.full(401, 200.5), np.arange(401) + 0.5, np.ones(401)], 1)
        rays = rays @ np.linalg.inv(cam.K).T @ rot.T
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        scene = renderer._light(UTC, sun, True, False)
        scene.page, pixel = renderer._hold(o, None, 1e-3)
        dev = renderer.atlas.wp_device
        out = wp.zeros(401, dtype=float, device=dev)
        wp.launch(reach_k, dim=401, device=dev, inputs=[
            scene, renderer._view(o, np.eye(3), 1, 1, pixel),
            wp.array(np.float32(rays), dtype=wp.vec3, device=dev), out])  # fmt: skip
        first = int(np.argmax(out.numpy() > 0))
        assert first == pytest.approx(200.5, abs=3), (lat, r)  # (0.005 deg a pixel)


def test_an_image_depends_on_nothing_before(renderer, smooth):
    import torch

    cam, other = view(5, 10, 224e3, to=(0, 20)), view(-20, 200, 224e3)
    sun = unit(60, 10)
    first = renderer.render(cam, UTC, supersample=2, sun=sun)
    renderer.render(other, "2025-11-20T18:00:00Z")
    again = renderer.render(cam, UTC, supersample=2, sun=sun)
    assert np.isfinite(first).all() and first.max() > 0 and np.array_equal(first, again)
    part = renderer.render(cam, UTC, supersample=2, sun=sun, rows=(20, 40))
    assert np.abs(part - first[20:40]).max() < 0.02 * first.max()  # (another grid of the glow)
    whole = renderer.render(cam, UTC, sun=sun, as_tensor=True)
    hidden = torch.zeros((64, 96), dtype=torch.bool, device=renderer.device)
    hidden[10:40, 20:70] = True
    behind, fill = renderer.render_behind(cam, UTC, hidden, sun=sun)
    assert (behind[hidden] == 0).all() and torch.equal(behind[~hidden], whole[~hidden])
    assert fill(hidden) and torch.equal(behind, whole)


def test_the_glows_grid_is_not_seen(renderer, monkeypatch):
    """The limb against the Sun, where the light changes the most between two rays of the grid: as
    with a ray of it by the pixel."""
    from orbital_earth.frames import Camera
    from orbital_earth.mars import render as module

    p = frames.geodetic_to_mars(0, 0, 224e3)
    dip = math.acos(frames.MARS_RADIUS / (frames.MARS_RADIUS + 224e3))
    at = lambda a: np.array([-math.sin(a), math.cos(a), 0.0])  # noqa: E731
    cam = Camera.looking_at(p, p + 1e6 * at(dip - 0.02), 240, 180, 12.0, up=(1, 0, 0))
    coarse = renderer.render(cam, UTC, sun=at(dip + 0.1))
    monkeypatch.setattr(module, "MOST", 1)
    fine = renderer.render(cam, UTC, sun=at(dip + 0.1))
    assert fine.max() > 0.05 and np.abs(coarse - fine).max() < 0.06 * fine.max()


def test_the_ice_is_lit_once(renderer, monkeypatch):
    """A thin haze of ice at the limb, the Sun over it: its column times the light it scatters
    once, and a little of the ground's."""
    ice = 0.004
    p = frames.geodetic_to_mars(0, 0, 224e3)
    r, low = frames.MARS_RADIUS + 224e3, frames.MARS_RADIUS + atmosphere.ICE_AT
    dip = math.acos(low / r)
    d = np.array([-math.sin(dip), math.cos(dip), 0.0])
    sun = p + d * r * math.sin(dip)
    from orbital_earth.frames import Camera

    cam = Camera.looking_at(p, p + 1e6 * d, 9, 9, 0.05, up=(1, 0, 0))
    seen = []
    for depth in (0.0, ice):
        monkeypatch.setattr(atmosphere, "ice_map", lambda when, x=depth: np.full((60, 120), x))
        renderer._hour = None
        seen.append(renderer.render(cam, UTC, sun=sun / np.linalg.norm(sun))[4, 4, 0])
    renderer._hour = None
    s = np.linspace(-1.2e6, 1.2e6, 20001)
    z = np.hypot(low, s) - low
    column = ice * optics._integral(np.exp(-0.5 * (z / atmosphere.ICE_DEEP) ** 2), s)
    column /= math.sqrt(2 * math.pi) * atmosphere.ICE_DEEP
    once = 0.25 * (0.9 * 0.64 / 1.36**1.5 + 0.1)
    # (the dust before it, 0.5 over the ground, takes more than the ground gives)
    got = (seen[1] - seen[0]) / frames.sun_irradiance(UTC) / column
    assert 0.3 * once < got < once


def test_the_exposure_follows_the_suns_distance(renderer):
    """The same view at the perihelion and at the aphelion: the white goes with the light."""
    cam, sun = view(0, 0, 224e3), unit(40, 0)
    whites = []
    for when in ("2026-04-15T00:00:00Z", "2027-02-25T00:00:00Z"):
        image = renderer.render(cam, when, sun=sun)
        whites.append(renderer.sequence_white(image, cam, when, sun=sun)
                      / frames.sun_irradiance(when))  # fmt: skip
    assert whites[0] == pytest.approx(whites[1], rel=0.25)  # (the dust is not the same)
    assert whites[0] < 1.5 * renderer.mean_white(1.0)


def test_the_exposure_looks_at_the_air():
    """A ground in shadow under a bright limb: the air is not burnt; a dim one changes nothing."""
    from orbital_earth.moon.render import sequence_white

    ground = np.full(5000, 0.002)
    alone = sequence_white(ground, 0.05)
    assert sequence_white(ground, 0.05, air=np.full(5000, 1e-4)) == pytest.approx(alone)
    bright = sequence_white(ground, 0.05, air=np.full(5000, 0.1))
    assert bright > alone and look.SEQUENCE_LEVEL * bright >= 0.1 * 0.999


def test_night_and_twilight(renderer):
    """Black far in the night; the air's light after the sunset fades without a step."""
    cam = view(0, 0, 224e3)
    light = [renderer.render(cam, UTC, sun=unit(a, 0))[32, 48, 0]
             for a in (80, 86, 90, 93, 96, 100, 106, 120, 180)]  # fmt: skip
    assert all(a >= b for a, b in zip(light, light[1:], strict=False))
    assert light[2] > 1e-3 and light[-1] == 0 and light[-2] == 0


def test_environment_is_the_render(renderer):
    """The same light in both images, on the limb and on the ground."""
    from orbital_earth.frames import Camera, latlong_directions

    p, sun = frames.geodetic_to_mars(5, 10, 224e3), unit(60, 10)
    env = renderer.environment(p, UTC, width=512, sun=sun)
    dirs = latlong_directions(512)
    seen = env.max(-1) > 0.02
    for i, j in np.argwhere(seen)[:: max(1, int(seen.sum()) // 12)]:
        cam = Camera.looking_at(p, p + dirs[i, j] * 1e6, 9, 9, 0.7, up=(0.3, 0.2, 1.0))
        got = renderer.render(cam, UTC, sun=sun)
        around = got.reshape(-1, 3)
        assert (env[i, j] >= around.min(0) * 0.93).all()
        assert (env[i, j] <= around.max(0) * 1.07).all()


def test_steps_and_server_of_mars(renderer, smooth):
    from orbital_earth.server import Session
    from orbital_earth.steps import Step, demo_steps

    assert is_product(smooth, "mars") and not is_product(smooth)
    for i, d in enumerate(demo_steps(UTC, 5.0, 10.0, 224.0, seconds=1.0, fps=2.0, body="mars")):
        step = Step.from_dict(json.loads(json.dumps(d)), i)
        assert isinstance(step.stage, frames.MarsStage)
        assert 0 <= step.stage.sunlight(step.when).max() < 0.53
    stage = frames.MarsStage.enu(0, 180, 224e3)
    cam = {"world_from_camera": np.eye(4).tolist(), "K": view(0, 180, 2e5).K.tolist(),
           "width": 96, "height": 64, "world_to_ecef": stage.world_to_ecef.tolist()}  # fmt: skip
    frame = np.zeros((64, 96, 4), np.float32)
    frame[20:40, 30:60] = (0.4, 0.4, 0.4, 1)
    head = {"op": "compose", "camera": cam, "utc": UTC, "supersample": 2, "sequence": "a",
            "dt": 0.0, "reply": "raw", "shape": [64, 96, 4], "dtype": "float32",
            "payload": frame.nbytes}  # fmt: skip
    sent = json.dumps(head).encode() + b"\n" + frame.tobytes()
    sent += json.dumps({"op": "environment", "position_ecef": stage.origin.tolist(), "utc": UTC,
                        "axes": stage.axes.tolist(), "width": 64,
                        "reply": "raw"}).encode()  # fmt: skip
    out = io.BytesIO()
    Session(renderer).run(io.BytesIO(sent + b'\n{"op": "quit"}\n'), out)
    out.seek(0)
    answers = []
    while line := out.readline():
        a = json.loads(line)
        assert "error" not in a, a
        answers.append((a, out.read(a.get("payload", 0))))
    composed, environment = (next(x for x in answers if len(x[1]) == n)
                             for n in (64 * 96 * 3, 32 * 64 * 12))  # fmt: skip
    image = np.frombuffer(composed[1], np.uint8).reshape(64, 96, 3)
    assert image[:15].mean() > 40 and np.isfinite(composed[0]["white"])
    env = np.frombuffer(environment[1], np.float32).reshape(32, 64, 3)
    assert env[:12].max() == 0 and env[20:].min() > 0
