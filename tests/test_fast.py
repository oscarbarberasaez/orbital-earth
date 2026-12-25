"""The renderer's backends (torch, and the Warp kernel of orbital_worlds.fast) and the tiled
patch's independence of its box."""

import importlib.util
import json
import math
import os

import numpy as np
import pytest
import torch

from orbital_worlds import Camera, CameraModel, EarthRenderer
from orbital_worlds._core import EARTH_RADIUS, drop_cuda_graphs
from orbital_worlds.atmosphere import Atmosphere
from orbital_worlds.globe import Globe, Texture

WHEN = "2026-09-22T12:00:00Z"
SUN = (0.8, 0.6, 0.0)  # the Sun over 0 N 37 E (ECEF)
HAS_WARP = importlib.util.find_spec("warp") is not None
HAS_CUDA = torch.cuda.is_available()
needs_warp = pytest.mark.skipif(not (HAS_WARP and HAS_CUDA),
                                reason="needs warp-lang and a CUDA GPU")  # fmt: skip
# the devices of the tests of the warp backend: Warp's CPU backend runs the same kernels (the
# CI's, without a GPU: slow, hence the small images), and a CUDA GPU
WARP_DEVICES = [pytest.param("cpu", marks=pytest.mark.skipif(not HAS_WARP,
                                                             reason="needs warp-lang")),
                pytest.param("cuda", marks=needs_warp)]  # fmt: skip
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not HAS_CUDA,
                                                                reason="needs a CUDA GPU"))]


def _globe(atm, height=90, width=180):
    """Ocean west of 0 E, land east; a band of thick cloud between 30 N and 40 N and a broken
    one between 0 and 20 N."""
    image = np.empty((height, width, 3), np.uint8)
    image[:, : width // 2] = (2, 18, 60)
    image[:, width // 2 :] = (150, 120, 80)
    ground = Texture.from_srgb(image, atm.device, torch.float16)  # the products' textures
    lat = 90 - (np.arange(height) + 0.5) * 180 / height
    lon = -180 + (np.arange(width) + 0.5) * 360 / width
    own = np.zeros((height, width, 3), np.float32)
    own[(lat > 30) & (lat < 40)] = 0.7
    broken = ((lat[:, None] > 0) & (lat[:, None] < 20)) & (np.sin(np.radians(lon) * 9) > 0)
    own[broken] = 0.5
    own = torch.as_tensor(own, device=atm.device)
    alpha = (torch.clamp((own[..., 1] - 0.03) / 0.05, 0, 1) * 255).to(torch.uint8)
    return Globe(ground, own, alpha, 2000.0, atm, {"volume_steps": 16}, dtype=torch.float16)


def _renderer(device, backend="torch", aod=False, **kwargs):
    """A renderer of the synthetic globe; `aod`: with a day's aerosol map, optical depth 0.03 at
    180 W to 0.33 at 180 E (the profile's times ~0.25 to ~2.6); "mix": also its share of
    continental species, 0 at 90 S to 1 at 90 N; "brdf": no aerosol map, the land's
    bidirectional reflectance on; "fractions": that, and the texels' shares of open water (0
    to 1 from 180 W to 0 E, none on the land) and of ice (on the land, 0 to 1 northwards);
    "lights": no aerosol map, night lights on the land (one texel in four lit, read with the
    cubic B-spline)."""
    lights = aod == "lights"
    aod = False if lights else aod
    fractions = aod == "fractions"
    brdf = aod in ("brdf", "fractions")
    aod = False if brdf else aod
    atm = Atmosphere({"multiple_scattering": False, "steps": 8, "sun_steps": 8,
                      "surface_brdf": brdf}, device)  # fmt: skip
    globe = _globe(atm)
    if aod:
        lon = -180 + (np.arange(180) + 0.5) * 2
        globe.aod = torch.tensor(np.tile(0.03 + 0.3 * (lon + 180) / 360, (90, 1)),
                                 dtype=torch.float32, device=atm.device)  # fmt: skip
    if fractions:
        from orbital_worlds.globe import Texture

        share = np.zeros((90, 180, 3), np.float32)
        share[:, :90, 0] = np.linspace(0.0, 1.0, 90)[None, :]
        share[:, 90:, 1] = np.linspace(1.0, 0.0, 90)[:, None]
        globe.fractions = Texture.from_linear(share, atm.device, torch.uint8)
    if lights:
        from orbital_worlds.globe import Texture

        codes = np.zeros((90, 180, 1), np.uint8)
        codes[::2, 90::2] = 255
        globe.lights = Texture.from_srgb(codes, atm.device, torch.float16)
    if aod == "mix":
        lat = 90 - (np.arange(90) + 0.5) * 2
        globe.aod_continental = torch.tensor(np.tile(((lat + 90) / 180)[:, None], (1, 180)),
                                             dtype=torch.float32, device=atm.device)  # fmt: skip
    return EarthRenderer.from_parts(globe, None, atm, CameraModel(), backend=backend,
                                    **kwargs)  # fmt: skip


def _views(width=40, height=30):
    return {"nadir": Camera.over(32.0, 20.0, 420e3, 32.0001, 20.0, width, height, 30.0),
            "oblique": Camera.over(10.0, -10.0, 420e3, 25.0, 15.0, width, height, 40.0),
            "limb": Camera.over(10.0, -10.0, 420e3, 20.0, 40.0, width, height, 70.0)}  # fmt: skip


def test_the_backend_choice():
    r = _renderer("cpu", backend="auto")  # no CUDA device: the torch backend
    assert r.backend == "torch" and r.quality == "exact"
    with pytest.raises(ValueError):
        _renderer("cpu", backend="vulkan")
    with pytest.raises(ValueError):
        _renderer("cpu", backend="torch", quality="realtime")
    if not HAS_WARP:
        with pytest.raises(RuntimeError):
            _renderer("cpu", backend="warp")  # (asked for by name it runs on the CPU too)
    with pytest.warns(UserWarning):  # auto falling back to torch: the exact quality
        assert _renderer("cpu", backend="auto", quality="realtime").quality == "exact"


@pytest.mark.parametrize("aod", [False, True, "mix", "brdf", "fractions", "lights"])
@pytest.mark.parametrize("device", WARP_DEVICES)
def test_warp_matches_torch_on_a_synthetic_globe(device, aod):
    # the same maths: with the reference's jitter ("exact"), the two backends agree to float
    # rounding (the kernel's float32 sums in another order); also with the day's aerosol and
    # its continental share, and with the land's bidirectional reflectance
    ref = _renderer(device, backend="torch", aod=aod)
    fast = _renderer(device, backend="warp", jitter="exact", aod=aod)
    assert fast.backend == "warp"
    for name, cam in _views().items():
        for sun in (SUN, (-0.8, -0.6, 0.0)):  # day and night
            a = ref.render(cam, WHEN, sun=sun, as_tensor=True).double()
            b = fast.render(cam, WHEN, sun=sun, as_tensor=True).double()
            scale = float(a.max()) + 1e-12
            assert float((a - b).abs().max()) < 2e-3 * scale, (name, sun)
            assert float((a - b).abs().mean()) < 1e-4 * scale, (name, sun)


@pytest.mark.parametrize("target", [False, True])
@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_metering_in_one_kernel_is_the_torch_one(device, target):
    # one pixel in 2 x 2 of a frame with the ground, the air alone, space and a target: the same
    # kinds, the luminance and the Sun's cosine to the rounding of single precision, one white
    from orbital_worlds import look
    from orbital_worlds.fast.look import meter_samples

    r, ref = _renderer(device, backend="warp"), _renderer(device)
    w, h = 961, 541
    cam = Camera.over(10.0, 60.0, 2000e3, 10.0001, 60.0, w, h, 140.0)
    rgb = torch.rand((h, w, 3), device=device, generator=torch.Generator(device).manual_seed(5))
    alpha = None
    if target:
        alpha = torch.zeros((h, w), device=device)
        alpha[200:300, 400:500] = 1.0
    view = r.view(cam, WHEN, host=True)
    rays = view["frame_from_optical"].numpy() @ np.linalg.inv(np.array(cam.K))
    new = meter_samples(rgb, alpha, 2, look.LUMA, view["origin"].numpy(), rays,
                        view["sun"].numpy(), EARTH_RADIUS, EARTH_RADIUS + r.atmosphere.top)
    old = r._meter_samples(rgb, cam, WHEN, alpha, None, 2)
    assert new.shape == old.shape == (270 * 480, 3)
    assert set(old[:, 1].tolist()) == {0.0, 1.0, 2.0} | ({4.0} if target else set())
    assert torch.equal(new[:, 1], old[:, 1])
    assert float((new - old).abs().max()) < 5e-7
    white = r.sequence_white(rgb, cam, WHEN, alpha)
    assert white == pytest.approx(ref.sequence_white(rgb, cam, WHEN, alpha), rel=1e-6)
    finish = r.sequence_white_later(rgb, cam, WHEN, alpha)  # launched whole: the image let go
    rgb.zero_()
    assert finish() == white


@needs_warp
@pytest.mark.skipif("ORBITAL_WORLDS_GLOBE" not in os.environ,
                    reason="set ORBITAL_WORLDS_GLOBE to a global product")  # fmt: skip
def test_warp_matches_torch_on_the_global_product():
    globe = os.environ["ORBITAL_WORLDS_GLOBE"]
    ref = EarthRenderer(globe, backend="torch")
    fast = EarthRenderer(globe, backend="warp", jitter="exact")
    for name, cam in _views(96, 64).items():
        a = ref.render(cam, "2026-09-22T22:30:00Z", as_tensor=True).double()
        b = fast.render(cam, "2026-09-22T22:30:00Z", as_tensor=True).double()
        scale = float(a.max())
        assert float((a - b).abs().mean()) < 1e-3 * scale, name
        assert float(((a - b).abs() > 1e-2 * scale).double().mean()) < 1e-3, name


def _tiled_product(folder):
    """A tiled product of blocks of 4.5 deg, 64 px each (~8 km texels: a global layer of 2 deg
    texels is ~28 times coarser, as the real products) written around 0-20 N, 0-20 E, the rest
    the global layer's (a partial product; its own folder `folder / "globe"`). The clouds' own
    luminance and tops change from block to block: tops 2-11 km, highest in the east; no wind
    and no cirrus (the veil's orientation reaches ~1800 texels: blocks of 1024 px)."""
    import cv2

    px, deg = 64, 4.5
    rows, cols = round(180 / deg), round(360 / deg)
    globe = folder / "globe"
    globe.mkdir()
    cv2.imwrite(str(globe / "own.png"), np.full((90, 180, 3), 8, np.uint8))
    cv2.imwrite(str(globe / "surface.png"), np.full((90, 180, 3), 60, np.uint8))
    y, x = np.mgrid[0:px, 0:px]
    for r in range(15, 22):  # 22.5 N to 9 S
        for c in range(38, 47):  # 9 W to 31.5 E
            own = np.full((px, px, 3), 70 + 15 * ((r * 3 + c) % 7), np.uint8)
            own[np.sin(x / 3.0 + r) * np.sin(y / 4.0 + c) < -0.2] = 8  # broken: clear holes
            np.savez_compressed(folder / f"b{r:03d}_{c:03d}.npz", own=own,
                                surface=np.full((px, px, 3), 60, np.uint8),
                                fractions=np.stack([(4 * x).astype(np.uint8),
                                                    (4 * y).astype(np.uint8)], -1),
                                tops=np.full((px, px), 2000.0 + 1000.0 * (c - 38), np.float16),
                                thick=np.full((px, px), 1000.0, np.float16))  # fmt: skip
    (folder / "index.json").write_text(json.dumps({
        "deg_per_px": deg / px, "block_deg": deg, "block_px": px, "rows": rows, "cols": cols,
        "globe": str(globe)}))  # fmt: skip
    return folder


def _with_tiles(r, folder):
    """`r` drawing the tiled product in `folder` (as EarthRenderer(tiles=...) does), patches of
    2 x 2 blocks."""
    from orbital_worlds.tiled import TiledLayer

    r.tiled = TiledLayer(folder, r.atmosphere, r.globe.g)
    r.tiled_deg = 2 * r.tiled.block_deg
    r.tiled_box, r.tiled_pending, r.tiled_worker = None, None, None
    h = int(r.globe.ground.levels[0][1])
    r.globe_texel_m = math.pi * EARTH_RADIUS / h
    r.tiled.fade_m = r.globe_texel_m
    r.auto_prefetch = False
    return r


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_realtime_air_tables_converge_to_the_march(device):
    # quality "realtime" reads the air's marches and the airglow from tables of the exact march
    # made per frame: the same image from call to call, near the exact quality's and nearer
    # with finer tables; with the camera inside the air (no tables) the exact quality's image
    from orbital_worlds.fast import RealtimeOptions

    r = _renderer(device, backend="warp")
    fast = r._fast
    for name, cam in _views(64, 48).items():
        for sun in (SUN, (-0.8, -0.6, 0.0)):  # day, and night (the airglow)
            fast.quality = "exact"
            exact = r.render(cam, WHEN, sun=sun, as_tensor=True).double()
            scale = float(exact.max())
            assert scale > 0
            errors = []
            for u, phi in ((16, 8), (256, 64)):
                fast.options = RealtimeOptions(air_u=u, air_phi=phi, glow_u=4 * u,
                                               cloud_stride=0.0)  # fmt: skip
                fast.quality = "realtime"
                a = r.render(cam, WHEN, sun=sun, as_tensor=True).double()
                assert torch.equal(a, r.render(cam, WHEN, sun=sun, as_tensor=True).double())
                errors.append(float((a - exact).abs().mean()) / scale)
            assert errors[1] < 1e-3, (name, sun, errors)
            assert errors[1] < errors[0] or errors[0] < 1e-5, (name, sun, errors)
    low = Camera.over(10.0, -10.0, 60e3, 25.0, 15.0, 40, 30, 40.0)  # below the air's top
    fast.options = RealtimeOptions(cloud_stride=0.0)
    fast.quality = "exact"
    exact = r.render(low, WHEN, sun=SUN, as_tensor=True)
    fast.quality = "realtime"
    assert torch.equal(exact, r.render(low, WHEN, sun=SUN, as_tensor=True))


@pytest.mark.parametrize("aod", [True, "mix"])
@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_realtime_air_tables_take_the_days_aerosol(device, aod):
    # with the day's aerosol (the profile times 0.25 to 2.6 across the globe) the tables give
    # each ray its aerosol's transmittance exactly and its light linearly between the profile's
    # and none: near the exact march, and the map changes the image; with its continental
    # share, the phase mixed the same in both
    from orbital_worlds.fast import RealtimeOptions

    r = _renderer(device, backend="warp", aod=aod)
    plain = _renderer(device, backend="warp", aod=aod == "mix")  # the step before
    fast = r._fast
    for name, cam in _views(64, 48).items():
        fast.quality = "exact"
        exact = r.render(cam, WHEN, sun=SUN, as_tensor=True).double()
        scale = float(exact.max())
        fast.options = RealtimeOptions(cloud_stride=0.0)
        fast.quality = "realtime"
        a = r.render(cam, WHEN, sun=SUN, as_tensor=True).double()
        error = float((a - exact).abs().mean()) / scale
        assert error < 2e-3, (name, error)
        other = plain.render(cam, WHEN, sun=SUN, as_tensor=True).double()
        assert float((other - exact).abs().mean()) / scale > 5 * error, name
    fast.options = RealtimeOptions()


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_realtime_environment_reads_the_air_tables_near_the_march(device):
    # quality "realtime": an environment map above the air reads the air and the airglow
    # from tables over every direction (nadir to space, every azimuth), near the exact map
    from orbital_worlds.fast import RealtimeOptions

    r = _renderer(device, backend="warp")
    fast = r._fast
    position = 6.8e6 * np.array([0.6, 0.8, 0.0])
    for sun in (SUN, (-0.8, -0.6, 0.0)):  # day, and night (the airglow)
        fast.quality = "exact"
        exact = fast.environment(position, WHEN, width=64, sun=sun, as_tensor=True).double()
        fast.quality = "realtime"
        fast.options = RealtimeOptions(cloud_stride=0.0)
        table = fast.environment(position, WHEN, width=64, sun=sun, as_tensor=True).double()
        fast.options = RealtimeOptions(air_table=False, glow_table=False,
                                       cloud_stride=0.0)  # fmt: skip
        assert torch.equal(exact, fast.environment(position, WHEN, width=64, sun=sun,
                                                   as_tensor=True).double())  # fmt: skip
        assert float((table - exact).abs().mean()) < 2e-3 * float(exact.mean()), sun
    fast.options = RealtimeOptions()


@pytest.mark.parametrize("tiles", [False, True])
@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_realtime_cloud_march_is_nearer_the_converged_one(tmp_path, device, tiles):
    # quality "realtime" marches between the lowest base and the highest top of the clouds near
    # each ray, in stretches of its path across the ground read at their middle: with short
    # stretches, the image that the exact march converges to (nothing of a cloud left out); with
    # its own, nearer to it over the views than the exact march of all the globe's steps, and
    # in none much farther (the one straight down has the fewest stretches)
    from orbital_worlds.fast import RealtimeOptions

    r = _renderer(device, "warp")
    fast = r._fast
    if tiles:
        r = _with_tiles(r, _tiled_product(tmp_path))
        r._tiled_need = lambda view, camera: (10.0, 12.0, 10.0, 12.0)
        r.tiled_box = (9.0, 18.0, 9.0, 18.0)
        r.patch = r._assemble(r.tiled_box)
        views = {"tiles": Camera.over(11.0, -2.0, 420e3, 11.0, 12.0, 64, 40, 50.0)}
    else:
        views = _views(64, 48)
    r.globe.steps = 64

    def frame(cam, sun, quality, steps=64, **options):
        fast.quality, r.globe.steps = quality, steps
        fast.options = RealtimeOptions(air_table=False, glow_table=False, **options)
        return r.render(cam, WHEN, sun=sun, as_tensor=True).double()

    short = {"cloud_stride": 20.0, "cloud_steps": 1.0, "cloud_steps_min": 512}
    total = {"exact": 0.0, "realtime": 0.0}
    for name, cam in views.items():
        for sun in (SUN, (0.2, -0.95, 0.1)):  # high, and low
            true = frame(cam, sun, "exact", 2048)
            scale = float(true.max())
            assert scale > 0
            off = {k: float((v - true).abs().mean()) / scale for k, v in {
                "exact": frame(cam, sun, "exact"),
                "realtime": frame(cam, sun, "realtime"),
                "short": frame(cam, sun, "realtime", 2048, **short),
            }.items()}  # fmt: skip
            assert off["short"] < 0.2 * off["exact"], (name, sun, off)
            assert off["realtime"] < 1.2 * off["exact"], (name, sun, off)
            total = {k: v + off[k] for k, v in total.items()}
    assert total["realtime"] < total["exact"], total


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_realtime_cloud_march_keeps_the_clouds_where_a_patch_fades(tmp_path, device):
    # where a tiled patch fades into the global layer the march mixes both layers' heights, a
    # clear one's too: the patch's clouds at 9-10 km over a clear global layer (its heights
    # those of low clouds) are at every height between; pixel by pixel, not one is lost
    from orbital_worlds.fast import RealtimeOptions

    r = _with_tiles(_renderer(device, "warp"), _tiled_product(tmp_path))
    r._tiled_need = lambda view, camera: (10.0, 12.0, 23.0, 28.0)  # (fading to 1.5 deg around)
    r.tiled_box = (9.0, 18.0, 22.5, 31.5)
    r.patch = r._assemble(r.tiled_box)
    fast = r._fast
    fast.options = RealtimeOptions(air_table=False, glow_table=False, cloud_stride=20.0,
                                   cloud_steps=1.0, cloud_steps_min=512)  # fmt: skip
    r.globe.steps = 2048
    for cam in (Camera.over(11.0, 28.8, 420e3, 11.0, 28.8001, 48, 32, 12.0),
                Camera.over(11.0, 22.0, 420e3, 11.0, 28.8, 48, 32, 8.0)):  # fmt: skip
        fast.quality = "exact"
        true = r.render(cam, WHEN, sun=SUN, as_tensor=True).double()
        fast.quality = "realtime"
        a = r.render(cam, WHEN, sun=SUN, as_tensor=True).double()
        assert float((true.amax(-1) > 2.0 * float(true.min())).double().mean()) > 0.05  # (clouds)
        assert float((a - true).abs().max()) < 0.03 * float(true.max())


@pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang")
@pytest.mark.parametrize("columns", [512, 509])
def test_the_bounds_of_a_patchs_clouds_hold_every_cloud_near_each_block(columns):
    # cloud_span reads one block a sample: its lowest base and highest top must hold those of
    # every cloudy texel within half the samples' spacing of any of its points
    from types import SimpleNamespace as Space

    from orbital_worlds.fast.renderer import _bounds

    rng = np.random.default_rng(7)
    rows, deg = 256, 0.005
    top = torch.tensor(rng.uniform(1500.0, 12000.0, (rows, columns)), dtype=torch.float16)
    thick = (top * torch.tensor(rng.uniform(0.1, 0.9, top.shape), dtype=torch.float16)).half()
    cover = torch.tensor(rng.random(top.shape) < 2e-4, dtype=torch.float16)
    lat0 = 40.0
    patch = Space(cover=cover, top=top, thick=thick, lat0=math.radians(lat0),
                  lat1=math.radians(lat0 + rows * deg), span=math.radians(columns * deg))
    globe = Space(skip_max_path_m=240e3, skip_samples=16)
    b = _bounds(patch, globe).double()
    f = rows // b.shape[0]
    reach = globe.skip_max_path_m / (4 * globe.skip_samples)
    south, east = np.meshgrid(np.arange(rows) + 0.5, np.arange(columns) + 0.5, indexing="ij")
    metre = math.radians(deg) * EARTH_RADIUS
    assert cover.sum() > 10
    for i, j in zip(*np.nonzero(cover.numpy()), strict=True):
        lat = np.radians(lat0 + (rows - south) * deg)
        away = np.hypot((south - i - 0.5) * metre, (east - j - 0.5) * metre * np.cos(lat))
        near = np.unique(np.stack(np.nonzero(away < reach)) // f, axis=1)
        low, high = b[near[0], near[1]].T
        assert float(high.min()) >= float(top[i, j]) * (1 - 1e-3)
        assert float(low.max()) <= float(top[i, j]) - float(thick[i, j]) + 10.0
    assert float((b[..., 1] == 0).double().mean()) > 0.3  # (and nothing where there is none)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_adaptive_supersampling_is_the_whole_frames_where_it_refines(device):
    # quality "realtime" at supersample 2: each pixel's opposite corners, and every sub-ray
    # where they differ in a display (or a neighbour's do): those pixels are the whole
    # supersampled frame's to the bit, the others near it (nearer than one ray a pixel);
    # every pixel refined (a threshold under 0): the whole frame; the same frame twice
    from orbital_worlds.fast import RealtimeOptions

    r = _renderer(device, backend="warp", quality="realtime")
    fast = r._fast
    some = []
    for name, cam in _views(64, 48).items():
        for sun in (SUN, (-0.8, -0.6, 0.0)):  # day and night
            fast.options = RealtimeOptions(adaptive=False)
            full = r.render(cam, WHEN, supersample=2, sun=sun, as_tensor=True)
            one = r.render(cam, WHEN, sun=sun, as_tensor=True)
            fast.options = RealtimeOptions(adaptive_levels=-1.0)
            assert torch.equal(r.render(cam, WHEN, supersample=2, sun=sun, as_tensor=True),
                               full), (name, sun)  # fmt: skip
            fast.options = RealtimeOptions()
            chosen = []
            listed = fast._listed
            fast._listed = lambda c, w, h, chosen=chosen, listed=listed: (
                chosen.append(c) or listed(c, w, h))
            a = r.render(cam, WHEN, supersample=2, sun=sun, as_tensor=True)
            del fast._listed
            assert torch.equal(a, r.render(cam, WHEN, supersample=2, sun=sun, as_tensor=True))
            refined = chosen[0]
            assert torch.equal(a[refined], full[refined]), (name, sun)
            some.append(float(refined.float().mean()))
            err = float((a - full).abs().mean())
            assert err <= float((one - full).abs().mean()), (name, sun)
    assert max(some) > 0 and min(some) < 1, some  # (a smooth night seen from above: none)
    fast.options = RealtimeOptions()


@pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("share", [0.0, 0.1, 1.0])
def test_the_list_made_on_the_device_is_the_marked_pixels(device, share):
    # FastRenderer.compact: torch.nonzero's list, its length left on the device; with `fit`, its
    # first ones and the rest marked
    import warp as wp

    fast = _renderer(device, "warp")._fast
    gen = torch.Generator().manual_seed(3)
    mask = (torch.rand((37, 53), generator=gen) < share).to(device)
    want = torch.nonzero(mask.reshape(-1)).reshape(-1)
    marked = (mask, mask.to(torch.uint8) * 255, mask * 0.5)  # (any value but 0 marks)
    for fit, m in ((None, marked[0]), (100, marked[0]), (mask.numel(), marked[0]),
                   (None, marked[1]), (100, marked[1]), (None, marked[2])):  # fmt: skip
        listed = fast.compact(m, fit)
        count = int(wp.to_torch(listed.count)[0])
        assert count == want.numel()
        held = min(count, fit or count)
        assert held <= listed.most <= (fit or mask.numel())
        assert torch.equal(wp.to_torch(listed.idx)[:held].long(), want[:held])
        if fit == 100:
            assert torch.equal(torch.nonzero(listed.over).reshape(-1), want[held:])
        else:
            assert listed.over is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["torch", "hash", "exact", "realtime"])
def test_the_pixels_left_out_and_filled_later_are_the_renders_to_the_bit(kind, device):
    # render_behind leaves out the pixels a target hid in the frame before (0 for now) and
    # fills the ones the next frame shows: each the render's own value, a map made between
    # included; once another view is rendered it fills nothing (False). The torch backend
    # renders everything (no fill)
    if kind != "torch" and not HAS_WARP:
        pytest.skip("needs warp-lang")
    if kind == "torch":
        r = _renderer(device, "torch")
    else:
        r = _renderer(device, "warp", jitter="exact" if kind == "exact" else "hash",
                      quality="realtime" if kind == "realtime" else "exact")  # fmt: skip
    cam = _views(64, 48)["oblique"]
    hidden = torch.zeros((48, 64), dtype=torch.bool, device=device)
    hidden[10:30, 20:50] = True
    need = torch.zeros_like(hidden)
    need[10:30, 20:28] = True  # (the target moved: these are seen now)
    position = 6.8e6 * np.array([0.6, 0.8, 0.0])
    for ss in (1, 2):
        for sun in (SUN, (-0.8, -0.6, 0.0)):
            whole = r.render(cam, WHEN, supersample=ss, sun=sun, as_tensor=True)
            assert float(whole.max()) > 0
            out, fill = r.render_behind(cam, WHEN, hidden, supersample=ss, sun=sun)
            if kind == "torch":
                assert fill is None and torch.equal(out, whole)
                continue
            assert torch.equal(out[~hidden], whole[~hidden]) and not out[hidden].any()
            r.environment(position, WHEN, width=32, sun=sun)  # a map between
            assert fill(need)
            seen = ~hidden | need
            assert torch.equal(out[seen], whole[seen]) and not out[~seen].any()
    if kind != "torch":
        out, fill = r.render_behind(cam, WHEN, hidden, sun=SUN)
        r.render(cam, WHEN, sun=SUN)
        assert not fill(need) and not out[need].any()


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("subtexel", [False, True])
def test_warp_matches_torch_through_a_tiled_patch(tmp_path, device, subtexel):
    # the exact tier through a patch whose tops step from 2 to 11 km: the shell's span below the
    # tops near each ray, as PyTorch takes it. A coarse bound of the patch's tops (its 8 x 8
    # max, dilated) once lifted the shell around each high top in the exact tier too: the
    # march's steps longer there, ~1 % a pixel off PyTorch on the real tiled product. With the
    # cumulus smaller than the texel, the same cumulus in both
    box = (9.0, 18.0, 9.0, 18.0)
    cam = Camera.over(11.0, -2.0, 420e3, 11.0, 12.0, 64, 40, 50.0)
    frames = []
    for backend, kwargs in (("torch", {}), ("warp", {"jitter": "exact"})):
        (tmp_path / backend).mkdir()
        r = _renderer(device, backend, **kwargs)
        if subtexel:
            r.atmosphere.subtexel = {"ell_m": 6000.0, "r_c": 0.5, "width": 0.08, "dome": 0.2,
                                     "seed": 7919}  # fmt: skip
        r = _with_tiles(r, _tiled_product(tmp_path / backend))
        r._tiled_need = lambda view, camera: (10.0, 12.0, 10.0, 12.0)
        r.patch, r.tiled_box = r._assemble(box), box
        frames.append(r.render(cam, WHEN, sun=SUN, as_tensor=True).double().cpu())
    a, b = frames
    scale = float(a.max())
    assert scale > 0
    assert float((a - b).abs().max()) < 2e-3 * scale
    assert float((a - b).abs().mean()) < 1e-4 * scale


def test_the_subtexel_cumulus_keep_each_texels_cloud_in_the_mean():
    # a texel of own luminance r and cover c becomes the cumulus' reflectance r_c over a share
    # c r / r_c of it: the cloud's reflectance c r in the mean over the ground, the cumulus
    # whole (cover 0 or 1) but on their edges, none where the texel has no cloud; their domes
    # from a tenth of the column's height at the edge to all of it, a full texel flat
    from orbital_worlds.patch import subtexel_cover, subtexel_params

    sub = {"ell_m": 400.0, "r_c": 0.4, "width": 0.08, "dome": 0.2, "seed": 7919}
    params = subtexel_params(sub, "cpu")
    g = torch.Generator().manual_seed(3)
    lat = 0.7 + torch.rand(200000, generator=g, dtype=torch.float64) * 0.02
    lon = -1.3 + torch.rand(200000, generator=g, dtype=torch.float64) * 0.02
    unit = torch.stack([torch.cos(lat) * torch.cos(lon), torch.cos(lat) * torch.sin(lon),
                        torch.sin(lat)], dim=1).float()  # fmt: skip
    for share in (0.0, 0.02, 0.1, 0.25, 0.5, 0.8, 1.0):
        cover, q = subtexel_cover(torch.full((len(unit),), share), unit, params)
        assert abs(float(cover.mean()) - share) < 0.01, share
        whole = float(((cover == 0) | (cover == 1)).float().mean())
        assert whole > 0.85, (share, whole)
        assert float(q.min()) >= 0.1 - 1e-6 and float(q.max()) <= 1.0
        if share == 1.0:
            assert bool((q == 1).all())
        elif share > 0:  # higher inside the cumulus than at their edges
            edge = (cover > 0.05) & (cover < 0.95)
            inner = cover == 1
            assert float(q[inner].mean()) > float(q[edge].mean()) + 0.2, share
    assert float(subtexel_cover(torch.zeros(len(unit)), unit, params)[0].max()) == 0.0


def test_the_patch_with_subtexel_cumulus_keeps_the_relief_and_dims_by_share():
    # on loading, the coverage becomes the cloudy share (cover x r / r_c below r_c), the optical
    # depth the cumulus' (that of r_c); a texel brighter than r_c keeps its own
    from orbital_worlds.patch import patch_from_arrays

    atm = Atmosphere({"multiple_scattering": False}, "cpu")
    own = np.zeros((4, 4, 3), np.uint8)
    own[0] = 140  # ~0.26 linear
    own[1] = 230  # ~0.79
    meta = {"box_deg": {"lat_min": 0.0, "lat_max": 0.04, "lon_min": 0.0, "lon_max": 0.04},
            "deg_per_px": 0.01, "day": "2026-09-22"}  # fmt: skip
    plain = patch_from_arrays({"own": own}, meta, atm, 0.85)
    atm.subtexel = {"ell_m": 400.0, "r_c": 0.5, "width": 0.08, "seed": 7919}
    sub = patch_from_arrays({"own": own}, meta, atm, 0.85)
    assert sub.subtexel is not None and plain.subtexel is None
    r = ((140 / 255 + 0.055) / 1.055) ** 2.4
    c0 = plain.cover[0].float()
    assert torch.allclose(sub.cover[0].float(), c0 * r / 0.5, rtol=2e-3, atol=1e-3)
    assert bool((sub.tau[0] > plain.tau[0]).all())
    assert torch.equal(sub.cover[1], plain.cover[1]) and torch.equal(sub.tau[1], plain.tau[1])
    assert not sub.cover[2:].any() and not plain.cover[2:].any()
    for a, b in zip(sub.relief, plain.relief, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", ["torch", "warp", "realtime"])
def test_the_frame_does_not_depend_on_the_patch_box(tmp_path, backend, device):
    # the same view through two patches of different boxes that both hold what it needs: the
    # same image. Their boxes once set the march's shell (the patch's highest top anywhere in
    # it) and where the patch's tops and clouds counted (its box, not where it has a share):
    # a patch change made the clouds jump (a pop in the video)
    if backend != "torch" and not HAS_WARP:
        pytest.skip("needs warp-lang")
    kwargs = {"jitter": "exact"} if backend == "warp" else {}
    if backend == "realtime":
        backend, kwargs = "warp", {"quality": "realtime"}
    r = _with_tiles(_renderer(device, backend, **kwargs), _tiled_product(tmp_path))
    need = (10.0, 12.0, 10.0, 12.0)  # in one block; held by 2 x 2 blocks in 4 ways
    r._tiled_need = lambda view, camera: need
    # from the west, looking east past the need: the rays cross ground one patch holds and
    # the other does not (patches: the box and a block around it)
    cam = Camera.over(11.0, -2.0, 420e3, 11.0, 12.0, 64, 40, 50.0)
    frames = []
    for box in ((9.0, 18.0, 9.0, 18.0), (4.5, 13.5, 4.5, 13.5)):
        assert EarthRenderer._covers(box, need)
        r.patch, r.tiled_box = r._assemble(box), box
        drop_cuda_graphs()
        frames.append(r.render(cam, WHEN, sun=SUN, as_tensor=True).double().cpu())
    a, b = frames
    scale = float(a.max())
    assert scale > 0
    assert float((a - b).abs().max()) < 1e-4 * scale


@needs_warp
def test_the_veil_kernels_by_bands_are_the_whole_maps_to_the_bit(monkeypatch):
    # a patch assembled aside runs them by bands of rows (the frames' kernels go in between)
    from orbital_worlds import patch
    from orbital_worlds._core import paced
    from orbital_worlds.fast import veil

    gen = torch.Generator(device="cuda").manual_seed(5)
    rows, cols = 300, 400
    ang = torch.rand((rows, cols), generator=gen, device="cuda") * 6 - 3
    sheet = torch.rand((rows, cols), generator=gen, device="cuda")
    atm = Atmosphere({"multiple_scattering": False}, "cuda")
    out = []
    for band in (rows * cols, 7 * cols, 1):
        monkeypatch.setattr(veil, "LIC_BAND", band)
        monkeypatch.setattr(veil, "FILAMENTS_BAND", band)
        with paced(torch.cuda.current_stream()):
            out.append((patch._lic([sheet.clone()], rows, cols, 2, 40, ang,
                                   torch.device("cuda")),
                        patch.filaments(atm, ang, rows, cols, weights=sheet - 0.3,
                                        origin=(5000, 20000))))  # fmt: skip
    for lic, fibres in out[1:]:
        assert torch.equal(lic, out[0][0]) and torch.equal(fibres, out[0][1])


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_what_the_kernels_need_of_a_patch_is_made_once_and_goes_with_it(tmp_path, device):
    # made with the patch (in the prefetch's thread), not in the frame that takes it, and
    # freed with it
    import gc

    from orbital_worlds.fast import renderer

    r = _with_tiles(_renderer(device, "warp"), _tiled_product(tmp_path))
    r._prefetch_box(SWEEP[-1])
    patch = r.tiled_pending[1].result()[0]
    key = id(patch.cover)
    maps = renderer._PATCH_MAPS[key][1]
    assert renderer._patch_maps(patch, r.globe) is maps
    assert maps.box == tuple(float(t) for t in (patch.lat0, patch.lat1, patch.lon0, patch.span))
    assert torch.equal(maps.clouds4, torch.stack([patch.cover, patch.tau, patch.top, patch.thick],
                                                 dim=-1))  # fmt: skip
    _sweep(r, SWEEP[-1:])
    assert r.patch is patch and renderer._PATCH_MAPS[key][1] is maps
    r._give_up_patch()
    del patch, maps
    gc.collect()
    assert key not in renderer._PATCH_MAPS


@needs_warp
def test_the_veil_kernels_match_their_torch_code():
    # the cirrus veil's streaks (patch._lic) and fibres (patch.filaments) as Warp kernels: the
    # same maths as the PyTorch code, up to rounding (the noises are read at global texel
    # coordinates of thousands: their float32 rounding moves a few fibres a little)
    from orbital_worlds import patch

    gen = torch.Generator(device="cuda").manual_seed(3)
    rows, cols = 300, 400
    ang = torch.rand((rows, cols), generator=gen, device="cuda") * 6 - 3
    ang = torch.nn.functional.avg_pool2d(ang[None, None], 31, 1, 15)[0, 0] * 20
    sheet = torch.rand((rows, cols), generator=gen, device="cuda")
    weights = sheet - 0.3
    atm = Atmosphere({"multiple_scattering": False}, "cuda")
    out = {}
    try:
        for fast in (False, True):
            patch.WARP_VEIL = fast
            lic = patch._lic([sheet.clone()], rows, cols, 2, 40, ang, torch.device("cuda"))
            fib = patch.filaments(atm, ang, rows, cols, weights=weights, origin=(5000, 20000))
            out[fast] = lic, fib
    finally:
        patch.WARP_VEIL = True
    (lic0, fib0), (lic1, fib1) = out[False], out[True]
    assert lic1.shape == lic0.shape and fib1.shape == fib0.shape
    assert float((lic1 - lic0).abs().mean()) < 1e-5
    assert float(((lic1 - lic0).abs() > 1e-3).float().mean()) < 1e-3
    assert float(fib0.max()) > 0.5 and bool((fib0[weights <= 0] == 0).all())
    assert bool((fib1[weights <= 0] == 0).all())
    assert float((fib1 - fib0).abs().mean()) < 2e-3 * float(fib0.mean())  # (measured 5e-4)
    assert float((fib1 - fib0).abs().max()) < 0.02  # (measured 3e-3)


@pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang")
def test_the_host_day_test_never_misses_ground_at_night():
    # FastRenderer._all_day may skip the night gate and the Moon's pass only where no ground
    # point in view has the Sun's cosine to its vertical below 0.05 (kernels.dark_flags)
    from orbital_worlds.fast.renderer import _all_day

    rng = np.random.default_rng(3)
    said_day = 0
    for _ in range(400):
        o = rng.normal(size=3)
        o *= EARTH_RADIUS * rng.uniform(1.01, 2.0) / np.linalg.norm(o)
        s = rng.normal(size=3)
        s /= np.linalg.norm(s)
        if not _all_day(o, s):
            continue
        said_day += 1
        # the visible cap: ground points p with p . o >= R^2 (the horizon's circle)
        p = rng.normal(size=(20000, 3))
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        up = p[p @ o >= EARTH_RADIUS]
        assert (up @ s >= 0.05).all()
    assert said_day > 20


def _sweep(r, needs, hidden=None):
    """`r` rendering a view that follows the needs `needs` (east of 0-20 N, 0-20 E): its frames
    on the host and the box of each frame's patch (with `hidden`, through render_behind, its
    fills held, as the server holds a step's)."""
    frames, boxes, fills = [], [], []
    for need in needs:
        r._tiled_need = lambda view, camera, need=need: need
        lon = 0.5 * (need[2] + need[3])
        cam = Camera.over(11.0, lon - 12.0, 420e3, 11.0, lon, 64, 40, 50.0)
        if hidden is None:
            frame = r.render(cam, WHEN, sun=SUN, as_tensor=True)
        else:
            frame, fill = r.render_behind(cam, WHEN, hidden, sun=SUN)
            fills.append(fill)
        frames.append(frame.cpu())
        boxes.append(r.tiled_box)
    return frames, boxes, fills


SWEEP = [(10.0, 12.0, lon, lon + 2.0) for lon in np.arange(10.0, 25.0, 0.5)]


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("handover", ["prefetch", "single"])
def test_a_patch_given_up_is_let_go_before_the_next_is_assembled(tmp_path, handover, device):
    # the warp backend's Patch, the last view's fill and a fill its caller held (the server
    # holds a step's until its compose) kept the patch given up through the next one's
    # assembly: two patches in the GPU's memory where one was meant (2.5 GB more at 7168 px)
    import weakref

    from orbital_worlds.render import EarthRenderer

    r = _with_tiles(_renderer(device, "warp", handover=handover), _tiled_product(tmp_path))
    assemble, alive = r._assemble, []

    def watched(box, background=False):
        alive.append([ref() is not None for ref in refs])
        return assemble(box, background)

    refs = []
    r._assemble = watched
    hidden = torch.zeros((40, 64), dtype=torch.bool, device=device)
    hidden[10:20, 20:40] = True
    for need in SWEEP:
        _, _, fills = _sweep(r, [need], hidden)
        if r.patch is not None and (not refs or refs[-1]() is not r.patch.top):
            refs.append(weakref.ref(r.patch.top))
    assert len(alive) == (2 if handover == "single" else 4)
    assert all(not any(a) for a in alive)  # none alive when the next is assembled
    assert EarthRenderer._covers(r._held_box(), SWEEP[-1])
    assert fills[-1](hidden)  # the fill of the last view still works
    r._fast.release_patch()
    assert not fills[-1](hidden)  # (its patch let go since: nothing filled, and no error)


@pytest.mark.parametrize("device", WARP_DEVICES)
def test_the_patch_handed_over_lets_the_one_given_up_go_at_once(tmp_path, device):
    # the prefetch's handover gave the patch given up back to the GPU (empty_cache) while the
    # warp backend still held it: it stayed in PyTorch's pool (~3 GB at 7168 px). Let go at the
    # handover, without the garbage collector
    import gc
    import weakref

    r = _with_tiles(_renderer(device, "warp"), _tiled_product(tmp_path))
    hidden = torch.zeros((40, 64), dtype=torch.bool, device=device)
    hidden[10:20, 20:40] = True
    _, _, fills = _sweep(r, SWEEP[:1], hidden)
    old = weakref.ref(r.patch.top)
    r._prefetch_box(SWEEP[-1])
    r.tiled_pending[1].result()
    gc.disable()
    try:
        frames, boxes, _ = _sweep(r, SWEEP[-1:])
        assert old() is None and r.tiled_pending is None
    finally:
        gc.enable()
    assert not fills[0](hidden)  # (another view rendered since: nothing filled)


@pytest.mark.parametrize("device", WARP_DEVICES)
@pytest.mark.parametrize("handover", ["prefetch", "single"])
def test_letting_the_patch_go_leaves_the_frames_as_they_were_to_the_bit(tmp_path, monkeypatch,
                                                                        handover,
                                                                        device):  # fmt: skip
    # the same sweep with the patch given up as before (the renderer's reference alone, the
    # warp backend's kept): the same frames and the same patches; with a single patch the
    # patches change where the margin runs out
    from orbital_worlds.fast.renderer import FastRenderer
    from orbital_worlds.render import EarthRenderer

    product = _tiled_product(tmp_path)
    runs = []
    for release in (True, False):
        if not release:
            def kept(self):
                self.patch = None
                drop_cuda_graphs()

            monkeypatch.setattr(FastRenderer, "release_patch", lambda self: None)
            monkeypatch.setattr(EarthRenderer, "_give_up_patch", kept)
        r = _renderer(device, "warp", handover=handover)
        assert r.auto_prefetch is (handover == "prefetch")  # (render's own, then none here)
        runs.append(_sweep(_with_tiles(r, product), SWEEP))
    (a, boxes_a, _), (b, boxes_b, _) = runs
    assert boxes_a == boxes_b and len(set(boxes_a)) == (2 if handover == "single" else 4)
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    assert float(a[0].max()) > 0
