"""Mars: its frames against JPL Horizons, its air against DISORT and a Monte Carlo of the sphere
(their numbers kept here), and its images on a small synthetic product, in the server too."""

import io
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from orbital_worlds import look
from orbital_worlds.mars import atmosphere, frames, optics, photometry
from orbital_worlds.moon import is_product
from orbital_worlds.moon.product import build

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

    from orbital_worlds.frames import as_utc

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
    assert (atmosphere.sunlight([-3.6e6, 0, 0], UTC, sun=[1, 0, 0]) == 0).all()  # (its very axis)
    light = np.array([atmosphere.sunlight(behind(h), UTC) for h in np.arange(-10e3, 100e3, 5e3)])
    assert (np.diff(light, axis=0) > -1e-6).all() and light[0].max() == 0
    assert light[-1] == pytest.approx(1.0, abs=0.01)
    assert light[5, 1] < 0.2  # (at 15 km the dust still hides it)


def test_dust_profile():
    column, density, thin = optics.profiles()
    assert thin.min() >= 0 and thin.max() <= 1 and thin[:, optics.HEIGHTS < 25e3].max() == 0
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


def tables(name, **axes):
    """A folder with the tables of the scattered light of some columns of air: half a minute each on
    a CPU, so that they are kept from a run to the next (`optics.field` makes them again if what
    they come from changes)."""
    pytest.importorskip("warp")
    pytest.importorskip("torch")
    import tempfile

    folder = Path(tempfile.gettempdir()) / "orbital-worlds-tests" / name
    folder.mkdir(exist_ok=True, parents=True)
    optics.field(folder, axes=axes)
    return folder


@pytest.fixture(scope="session")
def air():
    return tables("dust-and-ice", tops=(60e3,), dusts=(0.2, 0.5, 1.5), ices=(0.0, 0.6),
                  heights=(24e3,))  # fmt: skip


@pytest.fixture(scope="session")
def other_air():
    return tables("tops", tops=(40e3, 80e3), dusts=(0.35, 2.4), ices=(0.0,), heights=(24e3,))


def test_scattered_light_is_disorts(air):
    """The light on the ground (the scattered and the scaled beam) over pi: PythonicDISORT 2.0.3
    with 32 streams, for a plane atmosphere, omega and phase as here: the haze, a layer over the
    dust."""
    pytest.importorskip("PythonicDISORT")
    from PythonicDISORT import pydisort

    field = optics.field(air)
    t, p = optics.phase()
    legendre = np.polynomial.legendre.legvander(np.cos(t), 80)
    peak, fine = optics.scaled()[0], optics.fine(len(t))
    _, density, thin = optics.profiles()
    k = optics.TOPS.tolist().index(60e3)
    above = optics.HEIGHTS >= 0
    over = optics._integral((density[k] * thin[k])[above], optics.HEIGHTS[above])
    for tau in (0.5, 1.5):
        a = optics.slots({n: field[n].tolist() for n in optics.AXES}).index((60e3, tau, 0, 24e3))
        for m in (0.7, 1.0):  # (high Suns: the sphere's path is the plane's to 0.3 %)
            b = int(np.argmin(np.abs(optics.SUNS - m)))
            m = float(optics.SUNS[b])
            omega = optics.omega(tau)  # (1.5: some of a storm's)
            keep = 1 - omega * peak
            for c in range(3):
                chi = np.array([
                    0.5 * optics._integral(legendre * (q[:, c] * np.sin(t))[:, None], t, axis=0)
                    for q in (fine, p)])  # fmt: skip
                depth = tau * optics.EXTINCTION[c]
                haze = depth * over * optics.hazed(tau)
                fluxes = pydisort(np.array([haze, depth]), np.array([1 - 1e-6, omega[c]]), chi, m,
                                  math.pi, 0.0, 32, f_arr=np.maximum(chi[:, 32], 0))  # fmt: skip
                want = sum(fluxes[2](depth)) / math.pi
                got = field["flux"][a, b, c] + m * math.exp(-depth * keep[c] / m)
                assert got == pytest.approx(want, rel=0.01)


@pytest.mark.gpu
def test_the_scattered_light_is_the_same_on_a_gpu(air):
    field = optics.field(air)
    pytest.importorskip("torch").cuda.is_available() or pytest.skip("no GPU")
    from orbital_worlds.mars import sphere

    source, ground, flux, back = sphere.Solver("cuda").solve(60e3, 0.5, 0.6, 24e3, optics.DEEPS[1])
    a = optics.slots({n: field[n].tolist() for n in optics.AXES}).index((60e3, 0.5, 0.6, 24e3))
    lit = source > 1e-3 * source.max()
    assert np.exp(np.float32(field["source"][a]))[lit] == pytest.approx(source[lit], rel=0.01)
    for name, x in (("ground", ground), ("flux", flux), ("back", back)):
        assert np.abs(field[name][a] - x).max() < 1e-3 * x.max()


def test_between_the_tables_columns():
    """What is linear in the axes comes back as it was from the tables, wherever it is asked."""
    wp = pytest.importorskip("warp")
    from orbital_worlds.mars import kernels as k

    a = {"tops": [2.0, 3, 5], "dusts": [0.1, 0.5, 2, 4], "ices": [0, 0.2, 1], "heights": [1.0, 3]}
    f, of = k.Field(), lambda x, t=float: wp.array(np.float32(x), dtype=t, device="cpu")
    f.tops, f.dusts = of(a["tops"]), of(np.log(a["dusts"]))
    f.ices, f.heights = of(np.log(np.add(a["ices"], optics.THIN))), of(a["heights"])
    f.suns = of([-1.0, 1.0])
    line = lambda t, d, i, h: 0.3 * t + np.log(d) + 2 * np.log(i + optics.THIN)  # noqa: E731
    x = np.array([line(*s) for s in optics.slots(a)])
    f.flux = of(np.zeros((len(x), 2, 3)), wp.vec3)
    f.deep, f.deeps = of(np.zeros((len(x), 1, 2, 4, 3)), wp.vec3), wp.vec3(*optics.DEEPS)
    f.back = of(np.repeat(x[:, None], 3, 1), wp.vec3)

    rng = np.random.default_rng(0)
    q = np.stack([rng.uniform(v[0], v[-1], 500) for v in a.values()], 1)
    out = wp.zeros(500, dtype=wp.vec3, device="cpu")
    wp.launch(_between_k(wp, k), dim=500, inputs=[f, of(q, wp.vec4), out], device="cpu")
    assert out.numpy()[:, 0] == pytest.approx(line(*q.T), abs=0.01)


def _between_k(wp, k):
    @wp.kernel
    def between_k(f: k.Field, q: wp.array(dtype=wp.vec4), out: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        slot, share, _high, _thin = k.slots(f, q[i][0], q[i][1], q[i][2], q[i][3])
        _sky, back = k.ground_flux(f, slot, share, 6.0e3, 0.0)
        out[i] = back

    return between_k


def test_the_forward_peak_broadens():
    """`optics.widened`: nothing with no other turn; with them, less light ahead and more beside
    it, and what is far from the Sun as it was."""
    w = optics.widened()
    away = np.degrees(np.linspace(0, 1, optics.AWAY) ** 2 * math.pi)
    assert (w[0] == 1).all()
    assert (np.diff(w[:, 0], axis=0) < 0).all()
    assert w[10, (away > 6) & (away < 8)].min() > 1.02
    assert np.abs(w[:8, away > 60] - 1).max() < 0.05


def test_the_antimeridian_is_closed():
    from orbital_worlds.mars.sources import closed

    a = np.array([[10, 20, -32768], [10, 20, 40]], np.int16)
    assert closed(a).tolist() == [[10, 20, 15], [10, 20, 40]]


def test_the_weathers_files(tmp_path):
    """A FITS image as MARCI's, a gap in it; its days; a map of frost, half a turn round."""
    import gzip

    from orbital_worlds.mars import sources

    def cards(**k):
        return "".join(f"{n:8}= {v:>20}".ljust(80) for n, v in k.items()) + "END".ljust(80)

    first = cards(SIMPLE="T", BITPIX=8, NAXIS=0).ljust(2880)
    head = cards(XTENSION="'IMAGE'", BITPIX=16, NAXIS=2, NAXIS1=3, NAXIS2=2, EXTNAME="'TAUICE'",
                 BSCALE=0.5, BZERO=1, BLANK=-9).ljust(2880)  # fmt: skip
    data = np.array([[0, 1, 2], [3, -9, 5]], ">i2").tobytes().ljust(2880, b"\0")
    path = tmp_path / "a.fits.gz"
    path.write_bytes(gzip.compress((first + head).encode() + data))
    image, _ = sources._fits(path)["TAUICE"]
    assert np.array_equal(image, [[1, 1.5, 2], [2.5, np.nan, 3.5]], equal_nan=True)

    days = sources.cloud_days()
    assert [c for c, _ in days] == list(range(5, 360, 10))
    assert all(len(set(f)) == sources.DAYS for _, f in days)

    (tmp_path / "frost").mkdir()
    x = np.zeros((1440, 2880), "<f4")
    x[:200, 1440:] = 1  # (the map's 0 to 180 E, north)
    for a in range(0, 360, 10):
        (tmp_path / "frost" / f"frost_{a:03d}.vic").write_bytes(bytes(11520) + x.tobytes())
    sources.frost(tmp_path, tmp_path)
    cover = atmosphere.frost_map(tmp_path, UTC)
    assert cover[50, 300] == 1 and cover[50, 1000] == 0 and cover[300].max() == 0


def test_the_frosts_edge(tmp_path):
    """A chance of 0.7 is frost in the north's winter and the south's spring, not in the south's
    autumn."""
    np.save(tmp_path / "frost.npy", np.full((36, 8, 16), 178, np.uint8))
    covers = {}
    for when in ("2025-01-01T00:00:00Z", "2026-02-20T00:00:00Z", "2024-01-25T00:00:00Z"):
        covers[round(frames.season(when))] = atmosphere.frost_map(tmp_path, when)[[0, -1], 0]
    assert all(x[0] == 1 for x in covers.values())
    assert {ls: x[1] for ls, x in covers.items()} == {ls: float(ls > 180) for ls in covers}
    assert min(covers) < 60 and max(covers) > 180


def test_the_dust_is_the_dates(tmp_path):
    """Where a year was measured, its maps; before, after and in its gaps, the typical year's."""
    from orbital_worlds.frames import as_utc

    typical = np.array([0.0, 180.0]), np.full((2, 60, 120), 0.1, np.float32)
    mean = lambda when: float(atmosphere.dust_map(typical, as_utc(when), tmp_path).mean())  # noqa: E731
    assert mean("2018-07-01") == pytest.approx(0.26)
    n = round(360 / atmosphere.YEARS_STEP)
    years = np.full((13 * n, 60, 120), np.nan, np.float16)
    years[10 * n : 11 * n] = np.linspace(0, 1, n)[:, None, None]  # the year 34
    np.save(tmp_path / "dust_years.npy", years)
    assert divmod(frames.seasons(as_utc("2018-07-01")), 360)[0] == 34
    ls = frames.season(as_utc("2018-07-01"))
    assert mean("2018-07-01") == pytest.approx(2.6 * ls / (360 - atmosphere.YEARS_STEP), rel=2e-3)
    for other in ("1990-01-01", "2016-01-01", "2026-12-24"):
        assert mean(other) == pytest.approx(0.26)


def test_the_frost_is_brighter_in_the_spring():
    """Near the summer, as an albedo of 0.4; in autumn and winter, a third of that in red: the same
    in both hemispheres (rows from 90 N, a degree each)."""
    dim, bright = photometry.FROST
    north = atmosphere.frost_factor("2025-03-20T00:00:00Z", 180)  # Ls 59
    south = atmosphere.frost_factor("2024-08-01T00:00:00Z", 180)  # Ls 304
    assert (north[5:12] > 0.9 * bright).all() and np.allclose(north[150:], dim)
    assert (south[-12:-5] > 0.9 * bright).all() and np.allclose(south[:30], dim)


def test_the_dust_sends_light_back():
    """At 180 deg over its least: a peak, the lower the more the dust absorbs."""
    t, p = optics.phase(1441)
    assert 0.5 * optics._integral(p * np.sin(t)[:, None], t, axis=0) == pytest.approx(1, abs=1e-5)
    assert p[-1] / p.min(0) == pytest.approx([2.76, 2.32, 1.45], abs=0.01)


def test_the_clouds_about_a_pole():
    """There and back a map of clouds is itself, and even about the pole; what is read as cloud
    beside the ground's ice is not one, not even on the day whose mask lacks a piece."""
    from orbital_worlds.mars import sources

    lat, lon = (np.arange(n) + 0.5 for n in (1440, 2880))
    lat, lon = np.meshgrid(90 - lat / 8, np.radians(lon / 8), indexing="ij")
    x, y = (90 - lat) * np.cos(lon), (90 - lat) * np.sin(lon)
    smooth = np.float32(1 + 0.02 * x + 0.5 * np.sin(y / 9))
    for north in (True, False):
        m = smooth if north else smooth[::-1]
        back = sources._from_polar(sources._polar(m, north), north, 360)
        assert np.abs(back - (m[:360] if north else m[-360:]))[2:-2].max() < 0.01

    far = np.hypot(*np.mgrid[-447.5:448, -447.5:448]) / 8  # deg from the pole
    cap = far < 15
    ice = np.float32(np.where(far < 16.5, 0.8, 0.1))  # (a ring of 1.5 deg beside the cap)
    days = [(np.where(cap, 0, ice), ~cap, cap) for _ in range(6)]
    piece = cap & (np.arange(896) > 700)
    days.insert(0, (np.where(cap & ~piece, 0, ice), ~cap | piece, cap & ~piece))
    depth, seen = sources._cloud_map(days)
    assert depth.max() < 0.12 and depth[far > 20].min() > 0.08
    assert seen[far < 16].max() == 0


def test_a_map_of_clouds_gives_way_to_the_next(tmp_path):
    """In a day about the change of season: before and after it, each map alone."""
    x = np.zeros((36, 8, 16), np.uint8)
    x[17], x[18] = 100, 200
    np.save(tmp_path / "ice.npy", x)
    old, new = (4 * (c / 255) ** 2 for c in (100, 200))
    seen = {}
    for hour in range(0, 24 * 24, 6):
        when = np.datetime64("2025-11-18T00:00:00") + np.timedelta64(hour, "h")
        when = f"{when}Z"
        seen[frames.season(when)] = float(atmosphere.ice_map(tmp_path, when)[0, 0])
    ls, depth = np.array(list(seen)), np.array(list(seen.values()))
    assert np.allclose(depth[(ls > 171) & (ls < 179.7)], old)
    assert np.allclose(depth[(ls > 180.3) & (ls < 189)], new)
    assert (np.diff(depth) >= 0).all() and np.diff(depth).max() < 0.4 * (new - old)


def test_the_ices_phase():
    """Its mean over the sphere is 1, it is the line read off Wolff's figure out of its peak, and
    the share that goes on with the beam is not in the scaled depth."""
    t, p = optics.ice_phase()
    assert 0.5 * optics._integral(p * np.sin(t), t) == pytest.approx(1, abs=1e-6)
    assert np.interp(np.radians([30, 90, 150]), t, p) == pytest.approx([2.01, 0.162, 0.338],
                                                                       rel=0.01)  # fmt: skip
    f = optics.ice()
    assert optics.phases()[360, 3] == pytest.approx(0.162 / (1 - f), rel=0.01)
    assert 0.1 < f < 0.45


# --- a synthetic product --------------------------------------------------------------------------

FACTOR = 0.15


def make(out, relief, tau, air):
    shutil.copy(air / "air.npz", out / "air.npz")
    build(out, relief, lambda lat, lon, level: 0 * lat + FACTOR,
          lambda lat, lon: np.ones((*lat.shape, 3)), rows=6, log=lambda *_: None, body="mars",
          radius=frames.MARS_RADIUS, step=1.0,
          meta={"maps": ["around", "dust"]}, colour_rows=90)  # fmt: skip
    np.savez(out / "around.npz", np.full((90, 180, 3), FACTOR, np.float32))
    np.savez(out / "dust.npz", ls=np.array([0.0, 180.0]),
             maps=np.full((2, 60, 120), tau / 2.6, np.float32))  # fmt: skip
    return out


@pytest.fixture(scope="session")
def smooth(tmp_path_factory, air):
    return make(tmp_path_factory.mktemp("mars"), lambda lat, lon, level: 0 * lat, 0.5, air)


def renderer_of(folder, device="cpu"):
    pytest.importorskip("warp")
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    from orbital_worlds.mars.render import MarsRenderer
    from orbital_worlds.radiometry import CameraModel

    return MarsRenderer(folder, device=device, camera_model=CameraModel(k_rgb=(1, 1, 1)))


@pytest.fixture(scope="module", params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def renderer(smooth, request):
    return renderer_of(smooth, request.param)


# A Monte Carlo of the spherical atmosphere (backwards, 2 million paths, errors of 0.3 %): a depth
# of 0.5, the dust's top at 60 km, no ice, from 224 km over the equator. The Sun's zenith angle and
# azimuth (0: ahead) at the ray's lowest point: the radiance in red and in blue
MONTE_CARLO = [
    (40, 90, 5, 0.1853, 0.1314), (40, 90, 15, 0.1718, 0.1224), (40, 90, 30, 0.1166, 0.08634),
    (75, 0, 5, 2.392, 2.11), (75, 0, 15, 2.606, 2.293), (75, 0, 30, 2.747, 2.549),
    (75, 180, 15, 0.1902, 0.08903), (75, 180, 30, 0.1223, 0.06707),
    (40, 90, None, 0.1645, 0.1336),
]  # fmt: skip


def limb(renderer, case, monkeypatch, top=4, depth=0.5):
    """The render's (red, blue) of a case of `MONTE_CARLO`."""
    from orbital_worlds.frames import Camera

    monkeypatch.setattr(atmosphere, "dust_tops", lambda when: np.full(181, optics.TOPS[top]))
    monkeypatch.setattr(atmosphere, "dust_map",
                        lambda *_: np.full((60, 120), depth, np.float32))  # fmt: skip
    renderer._hour = None
    zenith, azimuth, height = case[:3]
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
    return out[0], out[2]


@pytest.mark.parametrize("case", MONTE_CARLO)
def test_limb_is_the_monte_carlos(renderer, case, monkeypatch):
    monkeypatch.setattr(atmosphere, "ice_map", lambda *_: np.zeros((60, 120), np.float32))
    assert limb(renderer, case, monkeypatch) == pytest.approx(case[3:], rel=0.085)


# Another Monte Carlo of the sphere (2 million paths, errors of 0.1 %), with the Sun low or set: the
# dust's top (of optics.TOPS: 40, 60 and 80 km), its depth, the zenith angle, the azimuth, the
# height; red and blue. Those of 40 and 80 km were seen by nothing while the tables were made
LOW_SUN = [
    (4, 0.2, 88, 180, 15, 0.117, 0.05426), (4, 0.5, 90, 30, 25, 0.3306, 0.2777),
    (4, 0.5, 92, 0, 25, 2.024, 2.788), (4, 0.5, 92, 180, 15, 0.07948, 0.03916),
    (4, 0.5, 94, 30, 15, 0.04381, 0.03835), (4, 1.5, 92, 30, 25, 0.03164, 0.02538),
    (4, 1.5, 96, 180, 25, 0.04477, 0.02078), (2, 0.35, 91, 120, 20, 0.03734, 0.02653),
    (2, 0.35, 95, 0, 20, 0.6262, 0.7482), (2, 0.35, 95, 20, 20, 0.1136, 0.09824),
    (2, 2.4, 91, 180, 20, 0.1113, 0.0381), (6, 0.35, 87, 0, 10, 3.386, 4.423),
    (6, 0.35, 95, 60, 20, 0.0254, 0.02093), (6, 2.4, 91, 20, 20, 0.006912, 0.004729),
    (6, 2.4, 95, 120, 30, 0.0188, 0.009407),
]  # fmt: skip


@pytest.fixture(scope="module", params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def other_renderer(other_air, tmp_path_factory, request):
    folder = make(tmp_path_factory.mktemp("tops"), lambda lat, lon, level: 0 * lat, 0.5, other_air)
    return renderer_of(folder, request.param)


@pytest.mark.parametrize("case", LOW_SUN)
def test_twilight_is_the_monte_carlos(renderer, other_renderer, case, monkeypatch):
    renderer = renderer if case[0] == 4 else other_renderer
    monkeypatch.setattr(atmosphere, "ice_map", lambda *_: np.zeros((60, 120), np.float32))
    out = limb(renderer, case[2:], monkeypatch, *case[:2])
    assert out == pytest.approx(case[5:], rel=0.09)


# The same Monte Carlo, from over the ground, with a cloud of ice of a depth of 0.6 about 24 km
# (deviation, 6 km) over the dust: the Sun's zenith angle, the view's, its azimuth, the I/F in
# red and in blue
CLOUDY = [
    (30, 0, 0, 0.2198, 0.1837), (30, 72, 0, 0.2805, 0.2333), (65, 0, 0, 0.1124, 0.09321),
    (65, 50, 90, 0.1386, 0.1134), (80, 50, 0, 0.1332, 0.1164), (80, 50, 180, 0.08847, 0.07361),
]  # fmt: skip


@pytest.mark.parametrize("case", CLOUDY)
def test_a_cloud_is_the_monte_carlos(renderer, case, monkeypatch):
    from orbital_worlds.frames import Camera

    monkeypatch.setattr(atmosphere, "ice_map", lambda *_: np.full((60, 120), 0.6, np.float32))
    monkeypatch.setattr(atmosphere, "ice_heights",
                        lambda when: (np.full(181, 24e3), np.full(181, 6e3)))  # fmt: skip
    monkeypatch.setattr(atmosphere, "dust_tops",
                        lambda when: np.full(181, optics.TOPS[4]))  # fmt: skip
    renderer._hour = None
    zenith, down, azimuth = np.radians(case[:3])
    squash = np.array([1, 1, frames.STRETCH])
    d = np.array([-math.cos(down), math.sin(down) * math.cos(azimuth),
                  math.sin(down) * math.sin(azimuth)])  # fmt: skip
    sun = np.array([math.cos(zenith), math.sin(zenith), 0]) / squash
    axis = np.cross([0, 0, 1.0], d)
    axis /= np.linalg.norm(axis)
    m = np.stack([axis, np.cross(d, axis), d], 1) / squash[:, None]
    camera = Camera((np.array([frames.MARS_RADIUS, 0, 0]) - 200e3 * d) / squash, m,
                    np.array([[4000, 0, 4.5], [0, 4000, 4.5], [0, 0, 1.0]]), 9, 9)  # fmt: skip
    out = renderer.render(camera, UTC, sun=sun / np.linalg.norm(sun))[4, 4]
    renderer._hour = None
    assert out[[0, 2]] / frames.sun_irradiance(UTC) == pytest.approx(case[3:], rel=0.12)


# And the sphere's, as LOW_SUN, with that cloud: grazing and twilight, where the sunlight crosses
# the clouds twice
CLOUDY_LIMB = [
    (85, 0, 15, 1.564, 1.779), (85, 0, 25, 4.521, 4.953), (85, 180, 25, 0.1791, 0.1627),
    (90, 180, 25, 0.1125, 0.103), (92, 0, 25, 0.05925, 0.06767), (92, 0, 35, 1.721, 1.877),
    (92, 8, 35, 0.4653, 0.5199), (92, 0, 50, 2.317, 3.072), (92, 180, 25, 0.07917, 0.07282),
    (94, 0, 35, 0.3893, 0.4526),
]  # fmt: skip


@pytest.mark.parametrize("case", CLOUDY_LIMB)
def test_a_cloud_at_the_limb_is_the_monte_carlos(renderer, case, monkeypatch):
    monkeypatch.setattr(atmosphere, "ice_map", lambda *_: np.full((60, 120), 0.6, np.float32))
    monkeypatch.setattr(atmosphere, "ice_heights",
                        lambda when: (np.full(181, 24e3), np.full(181, 6e3)))  # fmt: skip
    out = limb(renderer, case, monkeypatch)
    assert out == pytest.approx(case[3:], rel=0.1)


def test_a_cloud_throws_its_shadow_and_frost_is_bright(renderer, monkeypatch):
    """Under a clear sky beside a cloud's edge: darker with the Sun behind the cloud, the same with
    it on the other side. And the frost over a ground of 0.15."""
    sun = unit(30, 0)
    half = np.zeros((360, 720), np.float32)
    half[:, 360:] = 1.5  # (from 180 E on)
    monkeypatch.setattr(atmosphere, "ice_heights",
                        lambda when: (np.full(181, 30e3), np.full(181, 5e3)))  # fmt: skip
    lit = {}
    for name, ice in (("clear", 0 * half), ("cloud", half)):
        monkeypatch.setattr(atmosphere, "ice_map", lambda *_, x=ice: x)
        renderer._hour = None
        s = frames.geodetic_to_mars(0, 179.5) / frames.MARS_RADIUS
        east = np.array([-s[1], s[0], 0])
        for side in (1, -1):
            lit[name, side] = renderer.render(view(0, 179.5, 100e3, fov=1.0), UTC,
                                              sun=0.5 * s + side * 0.866 * east)[32, 48]
    # (the light comes in 52 km away at the cloud's height, and its edge is 30 km away)
    assert (lit["cloud", 1] < 0.93 * lit["clear", 1]).all()
    assert lit["cloud", -1] == pytest.approx(lit["clear", -1], rel=0.03)
    monkeypatch.setattr(atmosphere, "ice_map", lambda *_: 0 * half)
    for cover in (0.0, 1.0):
        monkeypatch.setattr(atmosphere, "frost_map", lambda *_, x=cover: 0 * half + x)
        renderer._hour = None
        lit[cover] = renderer.render(view(0, 0, 100e3), UTC, sun=sun)[32, 48]
    renderer._hour = None
    # (its factors at noon over the ground's: 2.7, 2.1 and 1.5; the dust hides a part)
    assert (lit[1.0] > np.array([1.8, 1.4, 1.2]) * lit[0.0]).all()


def view(lat, lon, altitude, to=None, width=96, height=64, fov=60.0):
    from orbital_worlds.frames import Camera, enu_axes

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
        from orbital_worlds.frames import Camera

        cam = Camera.looking_at(p, p + 1e6 * dip(edge), 401, 401, 2.0, up=up)
        import warp as wp

        from orbital_worlds.moon import kernels as k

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
    from orbital_worlds.frames import Camera
    from orbital_worlds.mars import render as module

    p = frames.geodetic_to_mars(0, 0, 224e3)
    dip = math.acos(frames.MARS_RADIUS / (frames.MARS_RADIUS + 224e3))
    at = lambda a: np.array([-math.sin(a), math.cos(a), 0.0])  # noqa: E731
    cam = Camera.looking_at(p, p + 1e6 * at(dip - 0.02), 240, 180, 12.0, up=(1, 0, 0))
    coarse = renderer.render(cam, UTC, sun=at(dip + 0.1))
    monkeypatch.setattr(module, "MOST", 1)
    fine = renderer.render(cam, UTC, sun=at(dip + 0.1))
    assert fine.max() > 0.05 and np.abs(coarse - fine).max() < 0.03 * fine.max()


def test_the_ice_is_lit_once(renderer, monkeypatch):
    """A thin haze of ice at the limb, the Sun over it: its column times the light it scatters
    once, and a little of the ground's."""
    ice = 0.004
    at, deep = (x[90] for x in atmosphere.ice_heights(UTC))
    p = frames.geodetic_to_mars(0, 0, 224e3)
    r, low = frames.MARS_RADIUS + 224e3, frames.MARS_RADIUS + at
    dip = math.acos(low / r)
    d = np.array([-math.sin(dip), math.cos(dip), 0.0])
    sun = p + d * r * math.sin(dip)
    from orbital_worlds.frames import Camera

    cam = Camera.looking_at(p, p + 1e6 * d, 9, 9, 0.05, up=(1, 0, 0))
    seen = []
    for depth in (0.0, ice):
        monkeypatch.setattr(atmosphere, "ice_map",
                            lambda *_, x=depth: np.full((60, 120), x))  # fmt: skip
        renderer._hour = None
        seen.append(renderer.render(cam, UTC, sun=sun / np.linalg.norm(sun))[4, 4, 0])
    renderer._hour = None
    s = np.linspace(-1.2e6, 1.2e6, 20001)
    z = np.hypot(low, s) - low
    column = ice * optics._integral(np.exp(-0.5 * (z / deep) ** 2), s)
    column /= math.sqrt(2 * math.pi) * deep
    once = 0.25 * 0.162  # (at 90 deg)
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
    pytest.importorskip("warp")
    pytest.importorskip("torch")
    from orbital_worlds.moon.render import sequence_white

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
    from orbital_worlds.frames import Camera, latlong_directions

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
    from orbital_worlds.server import Session
    from orbital_worlds.steps import Step, demo_steps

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
