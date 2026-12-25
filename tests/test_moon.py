"""The Moon: its frames against JPL Horizons, its photometry, its blocks and its images on a small
synthetic product (a sphere with craters), in the server too."""

import io
import json
import math

import numpy as np
import pytest

from orbital_worlds.moon import frames, is_product, photometry
from orbital_worlds.moon.product import Grid, Product, albedo_code, albedo_value, build

UTC = "2026-09-22T12:00:00Z"
# JPL Horizons, the Moon from the geocentre: the sub-observer and the sub-solar points (east
# longitude and latitude, deg)
HORIZONS = {
    "2026-01-15T00:00:00Z": (359.648911, 6.701951, 222.495983, -1.136010),
    "2026-06-20T06:00:00Z": (7.442741, 0.782641, 117.560070, 1.370311),
    "2026-12-23T12:00:00Z": (358.337292, -5.656648, 6.286670, -1.205129),
    "2030-03-03T03:00:00Z": (4.626869, -6.044398, 198.486659, 1.524387),
}


def unit(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


@pytest.mark.parametrize("when", HORIZONS)
def test_sun_and_earth_match_horizons(when):
    elon, elat, slon, slat = HORIZONS[when]
    angle = lambda a, b: np.degrees(np.arccos(np.clip(a @ b, -1, 1)))  # noqa: E731
    assert angle(frames.sun_direction(when), unit(slon, slat)) < 0.01
    assert angle(frames.earth_from_moon(when)[0], unit(elon, elat)) < 0.01


# NASA's catalogue of lunar eclipses (Espenak and Meeus): the greatest eclipse (UTC) and its gamma,
# the Moon's centre from the shadow's axis in the Earth's equatorial radii
@pytest.mark.parametrize(("greatest", "gamma"), [("2025-03-14T06:58:46Z", 0.3485),
                                                 ("2026-08-28T04:12:54Z", 0.4964)])  # fmt: skip
def test_eclipses_fall_on_their_date(greatest, gamma):
    from datetime import timedelta

    from orbital_worlds.frames import as_utc

    minutes = np.arange(-20, 20.1, 0.25)
    off = []
    for m in minutes:
        when = as_utc(greatest) + timedelta(minutes=float(m))
        earth, distance = frames.earth_from_moon(when)
        away = frames.sun_direction(when)  # (its parallax: the Sun from the Earth, not the Moon)
        sun = frames._sun_vector(when)
        axis = frames.eci_to_moon(when) @ sun - earth * distance
        off.append(np.linalg.norm(np.cross(earth * distance, axis / np.linalg.norm(axis))))
        assert away @ earth > 0.999
    assert abs(minutes[int(np.argmin(off))]) < 1.0
    assert min(off) / 6378137.0 == pytest.approx(gamma, abs=0.004)


def test_earth_shadow():
    when = "2025-03-14T06:58:46Z"
    umbra = frames.earth_shadow(np.zeros(3), when)
    assert 1e-6 < umbra[2] < umbra[1] < umbra[0] < 1e-3  # copper
    assert frames.earth_shadow(np.zeros(3), "2025-03-13T12:00:00Z") == pytest.approx(1.0)
    # what the engines' sun lamp takes, the date's distance with it
    stage = frames.MoonStage.enu(0, 0, 114e3)
    assert stage.sunlight(when).max() < 1e-2
    # from the axis out: never darker outwards, and the whole Sun at the edge
    from orbital_worlds.moon import eclipse

    theta, light = eclipse.profile(3.8e8, 1.49e11)
    lum = light @ np.array([0.2126, 0.7152, 0.0722])
    # (the middle has the light of the whole ring: a little more than the ring around it)
    out = theta > 0.4 * theta[-1]
    assert (np.diff(lum[out]) > -1e-6).all() and lum[-1] == pytest.approx(1, abs=1e-3)


def test_earthlight():
    """The full Earth's light: Robinson 2026's phase function and albedos, bluish."""
    full = frames.earthlight("2026-12-09T00:52:00Z")
    distance = frames.earth_from_moon("2026-12-09T00:52:00Z")[1]
    assert full[2] > full[1] > full[0]
    assert full[1] == pytest.approx(0.226 * (6.371e6 / distance) ** 2, rel=0.1)
    assert frames.earthlight("2026-12-23T18:00:00Z")[1] < 0.03 * full[1]  # (a full Moon's)


def test_orbit_and_stage():
    state = frames.circular_orbit(UTC, 0.0, 20.0, 114e3, 90.0)
    r = frames.MOON_RADIUS + 114e3
    period = 2 * math.pi * math.sqrt(r**3 / frames.MOON_GM)
    assert 115 * 60 < period < 120 * 60
    p0, v0 = state(0.0)
    p1, _ = state(period)
    assert np.linalg.norm(p0) == pytest.approx(r) and np.linalg.norm(v0) == pytest.approx(
        math.sqrt(frames.MOON_GM / r))
    turned = np.degrees(np.arctan2(p0[1], p0[0]) - np.arctan2(p1[1], p1[0]))
    assert turned == pytest.approx(360 / 27.3217 * period / 86400, rel=0.05)  # (the Moon's turn)
    stage = frames.MoonStage.lvlh(p0, v0)
    assert isinstance(stage, frames.MoonStage)
    assert stage.axes @ stage.sun(UTC) == pytest.approx(frames.sun_direction(UTC))
    assert frames.leo_equivalent(420e3) == pytest.approx(114.4e3, rel=0.01)


def test_sunlight_in_the_umbra():
    sun = frames.sun_direction(UTC)
    r = frames.MOON_RADIUS + 114e3
    assert frames.sunlight(sun * r, UTC) == 1.0
    assert frames.sunlight(-sun * r, UTC) == 0.0


def test_hapke():
    q = photometry.channel_parameters()
    for p in q:
        # reciprocity of the bidirectional reflectance: h(i, e) / mu0
        a, b = math.radians(50), math.radians(20)
        for psi in (0.3, 1.5, 2.8):
            g = math.acos(math.cos(a) * math.cos(b) + math.sin(a) * math.sin(b) * math.cos(psi))
            x = photometry.hapke(math.cos(a), math.cos(b), g, *p) / math.cos(a)
            y = photometry.hapke(math.cos(b), math.cos(a), g, *p) / math.cos(b)
            assert x == pytest.approx(y, rel=1e-6)
    assert photometry.normal_factor()[1] == pytest.approx(0.0766, rel=0.01)


def test_grid_covers_the_sphere():
    grid = Grid(12)
    assert grid.levels == 3
    for level in range(grid.levels):
        row, col = grid.blocks(level)
        n = grid.around[level][row]
        lat0, lat1 = (np.radians(90 - (row + e) * 180 / grid.rows[level]) for e in (0, 1))
        assert ((np.sin(lat0) - np.sin(lat1)) * 2 * np.pi / n).sum() == pytest.approx(4 * np.pi)
        lat, lon = grid.texels(level, 0, 0)
        assert np.abs(lat).max() <= 90 and lon[0, 5] != pytest.approx(lon[5, 5])  # over the pole
    assert albedo_value(albedo_code(0.07)) == pytest.approx(0.07, rel=0.01)


# --- a synthetic product: craters as cosine bowls -------------------------------------------------

CRATERS = [(5.0, 10.0, 120e3, 4000.0), (-20.0, 40.0, 200e3, 6000.0), (88.0, 0.0, 150e3, 5000.0)]


def relief(lat, lon, level=0):
    p = np.moveaxis(unit(lon, lat), 0, -1)
    h = 300.0 * np.sin(np.radians(lat) * 9) * np.cos(np.radians(lon) * 6) * np.cos(np.radians(lat))
    for clat, clon, radius, depth in CRATERS:
        d = np.arccos(np.clip(p @ unit(clon, clat), -1, 1))
        d = d * frames.MOON_RADIUS / radius
        h = h - depth * np.where(d < 1, 0.5 * (1 + np.cos(np.pi * d)), 0)
    return h


@pytest.fixture(scope="session")
def product(tmp_path_factory):
    out = tmp_path_factory.mktemp("moon")
    build(out, relief, lambda lat, lon, level: 0.07 + 0.02 * np.sin(np.radians(lon) * 20),
          lambda lat, lon: np.ones((*lat.shape, 3)), rows=12, log=lambda *_: None)  # fmt: skip
    return out


@pytest.fixture(scope="module", params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def renderer(product, request):
    pytest.importorskip("warp")
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    from orbital_worlds.moon.render import MoonRenderer

    return MoonRenderer(product, device=request.param)


def camera(lat, lon, altitude, to=None, width=96, height=64, fov=50.0):
    from orbital_worlds.frames import Camera

    p = frames.spherical_to_moon(lat, lon, altitude)
    q = frames.spherical_to_moon(*(to or (lat, lon)))
    up = None if to else frames.enu_axes(lat, lon)[:, 1]
    return Camera.looking_at(p, q, width, height, fov, up=p if up is None else up)


def test_product(product):
    assert is_product(product) and not is_product(product.parent)
    p = Product(product)
    h, a = np.empty((516, 516), np.int16), np.empty((516, 516), np.uint8)
    block = p.grid.base[1] + 3
    p.read(block, h, a)
    row, col = (x[3] for x in p.grid.blocks(1))
    assert np.abs(h * 0.5 - relief(*p.grid.texels(1, row, col))).max() <= 0.251


@pytest.mark.parametrize("place", [(5, 10), (-19, 42), (87.9, 5), (89.95, 100), (0, 359.9)])
def test_rays_meet_the_relief(renderer, place):
    """The distance along a camera's axis against bisection on the analytic relief."""
    import warp as wp

    from orbital_worlds.moon import kernels as k

    @wp.kernel
    def reach_k(s: k.Scene, view: k.View, rays: wp.array(dtype=wp.vec3),
                out: wp.array(dtype=float)):  # fmt: skip
        i = wp.tid()
        out[i] = k.reach(s, view.origin, view.below, rays[i], view.pixel)

    lat, lon = place
    cam = camera(lat, lon, 114e3, to=(lat - 4, lon + 1))
    o, rot = cam.position, cam.rotation
    dirs = (rot @ np.array([[0, 0, 1], [0.3, 0.2, 1], [-0.3, 0.1, 1], [0, 0.4, 1]]).T).T
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    s = renderer._light(UTC, None, True, False)
    s.page, pixel = renderer._hold(o, None, 1e-3)
    dev = renderer.atlas.wp_device
    out = wp.zeros(len(dirs), dtype=float, device=dev)
    wp.launch(reach_k, dim=len(dirs), device=dev, inputs=[
        s, renderer._view(o, np.eye(3), 1, 1, pixel), wp.array(dirs, dtype=wp.vec3, device=dev),
        out])  # fmt: skip
    for d, t in zip(dirs, out.numpy(), strict=True):
        ts = np.linspace(0, 1.2e6, 60001)
        p = o + ts[:, None] * d
        r = np.linalg.norm(p, axis=1)
        g = r - frames.MOON_RADIUS - relief(np.degrees(np.arcsin(p[:, 2] / r)),
                                            np.degrees(np.arctan2(p[:, 1], p[:, 0])))  # fmt: skip
        under = np.nonzero(g < 0)[0]
        if not len(under):
            assert t < 0
            continue
        i = under[0]
        true = ts[i - 1] + (ts[i] - ts[i - 1]) * g[i - 1] / (g[i - 1] - g[i])
        assert t == pytest.approx(true, abs=25.0)


def test_shadows_match_a_dense_march(renderer):
    import warp as wp

    from orbital_worlds.moon import kernels as k

    rng = np.random.default_rng(1)
    sun = unit(98.5, 1.0)  # low over the craters at 5 N 10 E
    lats, lons = rng.uniform(1, 9, 400), rng.uniform(6, 14, 400)
    points = np.array([unit(lon, lat) for lat, lon in zip(lats, lons, strict=True)])
    s = renderer._light(UTC, sun, True, False)
    s.page, _ = renderer._hold(frames.spherical_to_moon(5, 10, 114e3), None, 1e-3)
    dev = renderer.atlas.wp_device
    out = wp.zeros(len(points), dtype=float, device=dev)
    wp.launch(k.shadow_k, dim=len(points), device=dev,
              inputs=[s, wp.array(points, dtype=wp.vec3, device=dev), 0, out])  # fmt: skip
    got = out.numpy()
    ll = lambda p: (np.degrees(np.arcsin(p[..., 2] / np.linalg.norm(p, axis=-1))),  # noqa: E731
                    np.degrees(np.arctan2(p[..., 1], p[..., 0])))
    start = points * (frames.MOON_RADIUS + relief(*ll(points)) + 0.5)[:, None]
    t = np.geomspace(500, 4e5, 4000)
    q = start[:, None] + t[None, :, None] * sun
    clear = np.linalg.norm(q, axis=-1) - frames.MOON_RADIUS - relief(*ll(q))
    least = np.clip((clear / t).min(1) / s.sun_radius, -1, 1)
    true = 0.5 + (least * np.sqrt(1 - least**2) + np.arcsin(least)) / np.pi
    assert 0.1 < true.mean() < 0.9  # (both lit and in shadow)
    assert np.abs(got - true).mean() < 0.02
    assert (np.abs(got - true) > 0.5).mean() < 0.01


def test_wide_map_is_read_at_the_pole():
    """A map wider than what cv2.remap takes, under a block that goes around the pole."""
    from orbital_worlds.moon.sources import Equirect

    width = 40000
    lat = np.radians(90 - (np.arange(300)[:, None] + 0.5) * 360 / width)
    lon = np.radians((np.arange(width) + 0.5) * 360 / width)
    a = Equirect(np.float32(np.sin(lat) + np.cos(lat) * np.cos(lon)), 0.0, 1, north=90.0)
    grid = Grid(96)
    for col in range(int(grid.around[0][0])):
        lat, lon = grid.texels(0, 0, col)
        true = np.sin(np.radians(lat)) + np.cos(np.radians(lat)) * np.cos(np.radians(lon))
        assert np.abs(a(lat, lon, 0) - true).max() < 1e-4


def test_latitude_holds_at_the_poles(renderer):
    """To a metre on the ground, where an arcsine in single precision is off by hundreds."""
    import warp as wp

    from orbital_worlds.moon import kernels as k

    colatitude = np.geomspace(1e-4, 30, 200)
    lat = np.radians(np.concatenate([90 - colatitude, colatitude - 90]))
    points = np.stack([np.cos(lat) * 0.6, np.cos(lat) * 0.8, np.sin(lat)], 1) * frames.MOON_RADIUS
    dev = renderer.atlas.wp_device
    out = wp.zeros(len(lat), dtype=float, device=dev)
    wp.launch(k.latitude_k, dim=len(lat), device=dev,
              inputs=[wp.array(points, dtype=wp.vec3, device=dev), out])  # fmt: skip
    assert np.abs(out.numpy() - lat).max() * frames.MOON_RADIUS < 1


def test_kernel_hapke_is_the_reference(renderer):
    import warp as wp

    from orbital_worlds.moon import kernels as k

    rng = np.random.default_rng(2)
    i, e, psi = rng.uniform(0.02, 1.5, 500), rng.uniform(0.02, 1.4, 500), rng.uniform(0, 3.1, 500)
    g = np.arccos(np.cos(i) * np.cos(e) + np.sin(i) * np.sin(e) * np.cos(psi))
    dev = renderer.atlas.wp_device
    out = wp.zeros(500, dtype=wp.vec3, device=dev)
    factors = rng.uniform(0.03, 0.15, 500)  # seas, highlands and what is past them
    angles = np.stack([np.cos(i), np.cos(e), np.cos(g)], 1)
    wp.launch(k.hapke_k, dim=500, device=dev, inputs=[
        renderer._light(UTC, None, True, False), wp.array(factors, dtype=float, device=dev),
        wp.array(angles, dtype=wp.vec3, device=dev), out])
    ref = []
    for n, x in enumerate(photometry.mix_of(factors)):
        q = photometry.channel_parameters(x)
        ref.append([photometry.hapke(np.cos(i[n]), np.cos(e[n]), g[n], *p) for p in q])
        ref[-1] /= photometry.normal_factor(q)
    assert np.abs(out.numpy() - ref).max() < 0.012


def test_seas_send_more_light_back():
    """LROC's maps (Sato et al. 2014) at 643 nm, 5 deg from the Sun's way over 30: 1.86 a sea and
    1.72 the highlands; at 60 deg, the other way round (0.462 and 0.469)."""

    def over(ground, g):
        q = photometry.BANDS[643][ground]
        at = [float(photometry.hapke(math.cos(a), 1.0, a, *q)) for a in np.radians([g, 30])]
        return at[0] / at[1]

    assert [over(0, 5), over(1, 5)] == pytest.approx([1.86, 1.72], rel=0.015)
    assert [over(0, 60), over(1, 60)] == pytest.approx([0.462, 0.469], rel=0.015)


def test_image_depends_on_nothing_before(renderer, product):
    from orbital_worlds.moon.render import MoonRenderer

    cam, other = camera(5, 10, 114e3, to=(3, 14)), camera(-20, 200, 114e3)
    sun = unit(60, 10)
    first = renderer.render(cam, UTC, supersample=2, sun=sun)
    renderer.render(other, UTC, sun=sun)
    again = renderer.render(cam, UTC, supersample=2, sun=sun)
    fresh = MoonRenderer(product, device=str(renderer.device))
    fresh = fresh.render(cam, UTC, supersample=2, sun=sun)
    assert np.isfinite(first).all() and first.max() > 0
    assert np.array_equal(first, again) and np.array_equal(first, fresh)
    part = renderer.render(cam, UTC, supersample=2, sun=sun, rows=(20, 40))
    assert np.abs(part - first[20:40]).max() < 2e-3 * first.max()


def test_render_behind_and_fill(renderer):
    import torch

    cam, sun = camera(5, 10, 114e3), unit(60, 10)
    whole = renderer.render(cam, UTC, sun=sun, as_tensor=True)
    hidden = torch.zeros((64, 96), dtype=torch.bool, device=renderer.device)
    hidden[10:40, 20:70] = True
    behind, fill = renderer.render_behind(cam, UTC, hidden, sun=sun)
    assert (behind[hidden] == 0).all() and torch.equal(behind[~hidden], whole[~hidden])
    assert fill(hidden)
    assert torch.equal(behind, whole)


def test_flat_ground_has_the_maps_factor(renderer):
    """Seen from the zenith with the Sun at 30 deg, the image is the map: k I/F."""
    cam = camera(0.0, 180.0, 30e3, width=33, height=33, fov=2.0)
    out = renderer.render(cam, UTC, sun=unit(180 + 30, 0), night=False)[16, 16]
    lat, lon = 0.0, 180.0
    rise = relief(lat, lon + 0.01) - relief(lat, lon - 0.01)
    assert abs(rise / (np.radians(0.02) * frames.MOON_RADIUS)) < 0.01
    expected = np.array(renderer.camera_model.k) * frames.sun_irradiance(UTC) * 0.07
    assert out == pytest.approx(expected, rel=0.03)


def test_night_side_has_earthlight_alone(renderer):
    cam, sun = camera(0, 0, 114e3), unit(180, 0)
    assert renderer.render(cam, UTC, sun=sun).max() == 0
    new_moon = "2026-12-09T00:52:00Z"  # (the Earth full in the Moon's sky)
    dark = renderer.render(cam, new_moon)
    assert 0 < dark.max() < 1e-4


def test_earth_in_the_sky(renderer):
    """The Earth's disc in its place, of its size and its light (a Lambert sphere here)."""
    from orbital_worlds.frames import EARTH_RADIUS, Camera

    when = "2026-12-09T00:52:00Z"  # full
    towards, distance = frames.earth_from_moon(when)
    origin = frames.spherical_to_moon(0.0, 10.0, 114e3)
    cam = Camera.looking_at(origin, towards * distance, 200, 200, 3.0, up=(0, 0, 1.0))
    out = renderer.render(cam, when, supersample=2)
    lum = out @ np.array([0.2126, 0.7152, 0.0722])
    v, u = np.nonzero(lum > 0.02 * lum.max())
    assert (u.mean(), v.mean()) == pytest.approx((99.5, 99.5), abs=1.5)
    d = np.linalg.norm(towards * distance - origin)
    radius = EARTH_RADIUS / d * cam.K[0, 0]
    assert math.sqrt(len(u) / math.pi) == pytest.approx(radius, rel=0.04)
    # its light at the camera, over the Sun's
    omega = 1 / cam.K[0, 0] ** 2
    light = out.sum((0, 1)) * omega / math.pi / np.array(renderer.camera_model.k)
    assert light == pytest.approx(frames.earthlight(when) * frames.sun_irradiance(when), rel=0.4)
    # behind the Moon it is not drawn
    assert renderer.scene.sky_side > 0
    far = Camera.looking_at(-towards * 2e6, np.zeros(3), 100, 100, 20.0, up=(0, 0, 1.0))
    renderer.render(far, when)
    assert renderer.scene.sky_side == 0


def test_eclipse_on_the_ground(renderer):
    cam = camera(0.0, 0.0, 114e3)
    day = renderer.render(cam, "2025-03-14T00:00:00Z").mean((0, 1))
    umbra = renderer.render(cam, "2025-03-14T06:58:46Z").mean((0, 1))
    ratio = umbra / day
    assert 1e-6 < ratio[2] < ratio[0] < 1e-3


def test_a_satellite_keeps_its_light_under_the_white():
    pytest.importorskip("warp")
    pytest.importorskip("torch")
    from orbital_worlds.moon.render import sequence_white

    ground = np.full(5000, 0.05)
    alone = sequence_white(ground, 0.7)
    white = sequence_white(ground, 0.7, np.full(5000, 0.8))
    assert white == pytest.approx(0.8) and alone < white
    # the Sun in a mirror burns: no darker than for a white panel
    glint = sequence_white(ground, 0.7, np.full(5000, 40.0))
    assert glint == pytest.approx(1.0)
    assert sequence_white(ground, 0.7, np.full(5000, 40.0), 0.4) == pytest.approx(0.4)


def test_an_atlas_too_small_is_refused(product):
    pytest.importorskip("warp")
    pytest.importorskip("torch")
    from orbital_worlds.moon.render import MoonRenderer

    with pytest.raises(ValueError, match="coarsest"):
        MoonRenderer(product, device="cpu", slots=4)


def test_the_exposure_opens_to_the_earthlight():
    pytest.importorskip("warp")
    pytest.importorskip("torch")
    from orbital_worlds import look
    from orbital_worlds.moon.render import moon_white, sequence_white

    night = np.full(5000, 3e-6)
    white = sequence_white(night, 0.0)
    assert white == pytest.approx(3e-6 / look.MID_GREY, rel=0.01)
    last = white
    for lit in (5, 20, 50, 99, 101):  # the Sun reaching the view: without a step
        ground = night.copy()
        ground[:lit] = 0.02
        now = sequence_white(ground, 0.0)
        assert now >= last
        last = now
    assert last == pytest.approx(moon_white(0.0) / 2)  # (the most it opens by day)


def test_steps_around_the_moon():
    from orbital_worlds.steps import Step, demo_steps

    for i, d in enumerate(demo_steps(UTC, 5.0, 10.0, 114.0, seconds=1.0, fps=2.0, body="moon")):
        d = json.loads(json.dumps(d))
        step = Step.from_dict(d, i)
        assert isinstance(step.stage, frames.MoonStage)
        assert np.linalg.norm(step.stage.origin) == pytest.approx(frames.MOON_RADIUS + 114e3)
        shine = step.stage.sunlight(step.when)
        assert shine.shape == (3,) and 0 <= shine.min() <= shine.max() < 1.1
        if i == 0:
            p = frames.spherical_to_moon(5.0, 10.0, 114e3)
            assert step.stage.origin == pytest.approx(p, abs=1.0)


def test_server_serves_the_moon(renderer):
    from orbital_worlds.frames import latlong_directions
    from orbital_worlds.server import Session

    stage = frames.MoonStage.enu(5, 10, 114e3)
    pose = np.eye(4)  # an OpenGL camera looks along -Z: the nadir
    cam = {"world_from_camera": pose.tolist(), "K": camera(5, 10, 1e5).K.tolist(), "width": 96,
           "height": 64, "world_to_ecef": stage.world_to_ecef.tolist()}  # fmt: skip
    utc = "2026-09-22T12:00:00Z"
    frame = np.zeros((64, 96, 4), np.float32)
    frame[20:40, 30:60] = (0.4, 0.4, 0.4, 1)
    sent = b""
    for step in range(3):
        for name in ("a", "b"):  # two cameras in turn
            sent += json.dumps({"op": "earth", "id": f"{name}{step}", "camera": cam, "utc": utc,
                                "supersample": 2, "sequence": name}).encode() + b"\n"  # fmt: skip
        for name in ("a", "b"):
            head = {"op": "compose", "earth": f"{name}{step}", "camera": cam, "utc": utc,
                    "supersample": 2, "sequence": name, "dt": 0.1 if step else 0.0, "reply": "raw",
                    "shape": [64, 96, 4], "dtype": "float32", "payload": frame.nbytes}  # fmt: skip
            sent += json.dumps(head).encode() + b"\n" + frame.tobytes()
    sent += json.dumps({"op": "environment", "position_ecef": stage.origin.tolist(), "utc": utc,
                        "axes": stage.axes.tolist(), "width": 64,
                        "reply": "raw"}).encode()  # fmt: skip
    sent += b'\n{"op": "quit"}\n'
    out = io.BytesIO()
    Session(renderer).run(io.BytesIO(sent), out)
    out.seek(0)
    answers = []
    while line := out.readline():
        a = json.loads(line)
        assert "error" not in a, a
        answers.append((a, out.read(a.get("payload", 0))))
    composed = [(a, b) for a, b in answers if "white" in a]
    assert len(composed) == 6 and all(a["earth_reused"] for a, _ in composed)
    images = [np.frombuffer(b, np.uint8).reshape(64, 96, 3) for _, b in composed]
    assert np.array_equal(images[0], images[1]) and images[0].std() > 0
    env = np.frombuffer(answers[-2][1], np.float32).reshape(32, 64, 3)
    assert np.isfinite(env).all()
    # over the horizon the sky is black but for the Earth
    to_earth, distance = frames.earth_from_moon(utc)
    earth = distance * to_earth - stage.origin
    away = latlong_directions(64)[:14] @ stage.axes.T @ earth / np.linalg.norm(earth)
    assert env[:14][away < np.cos(np.radians(6))].max() == 0
