"""End-to-end renders of a small synthetic Earth (CPU; on the GPU too when there is one)."""

import json
import math

import cv2
import numpy as np
import pytest
import torch

from orbital_worlds import Camera, CameraModel, EarthRenderer, composite_hdr, composite_ldr
from orbital_worlds.atmosphere import Atmosphere
from orbital_worlds.clouds import profile, profile_integral
from orbital_worlds.frames import as_utc, spherical_to_ecef, sun_irradiance
from orbital_worlds.globe import Globe, Texture
from orbital_worlds.patch import load_patch

OCEAN = (2, 18, 60)  # sRGB codes of a clear ocean (~0.001, 0.006, 0.045)
LAND = (150, 120, 80)
SUN_OVER_0_0 = (1.0, 0.0, 0.0)  # the Sun over 0 N 0 E (ECEF)


def synthetic_globe(atm, height=90, width=180):
    """Ocean west of 0 E, land east; a band of thick cloud between 30 N and 40 N."""
    image = np.empty((height, width, 3), np.uint8)
    image[:, : width // 2] = OCEAN
    image[:, width // 2 :] = LAND
    ground = Texture.from_srgb(image, atm.device)
    lat = 90 - (np.arange(height) + 0.5) * 180 / height
    own = np.zeros((height, width, 3), np.float32)
    own[(lat > 30) & (lat < 40)] = 0.7
    own = torch.as_tensor(own, device=atm.device)
    lum = own[..., 1]
    alpha = (torch.clamp((lum - 0.03) / 0.05, 0, 1) * 255).to(torch.uint8)
    return Globe(ground, own, alpha, 2000.0, atm, {"volume_steps": 16})


def renderer(device="cpu", multiple=False, patch=None):
    atm = Atmosphere({"multiple_scattering": multiple, "steps": 8, "sun_steps": 8}, device)
    globe = synthetic_globe(atm)
    if patch is not None:
        patch = load_patch(patch, atm, globe.g)
    return EarthRenderer.from_parts(globe, patch, atm, CameraModel())


def nadir_camera(lat, lon, size=(24, 16), fov=10.0, altitude=400e3, spherical=False):
    return Camera.over(lat, lon, altitude, lat + 1e-4, lon, size[0], size[1], fov,
                       spherical=spherical)  # fmt: skip


WHEN = "2026-09-22T12:00:00Z"


@pytest.fixture(scope="module")
def cpu_renderer():
    return renderer()


def test_the_settings_are_taken_by_keyword_only():
    """globe and patch by position, the rest by keyword: a 1.0.0 call such as
    EarthRenderer(globe, patch, "cuda") is refused before anything is loaded."""
    with pytest.raises(TypeError):
        EarthRenderer("no-globe", None, "cpu")


@pytest.mark.parametrize("device", ["cpu"] + ["cuda"] * torch.cuda.is_available())
def test_the_metering_in_two_halves_is_the_metering(device):
    # sequence_white_later launches its work on the device and reads it later, in another thread,
    # the image changed meanwhile: the white of the pixels' own percentiles and mean cosine
    from concurrent.futures import ThreadPoolExecutor

    from orbital_worlds import look
    from orbital_worlds._core import EARTH_RADIUS, pixel_rays, ray_sphere

    r = renderer(device)
    cam = nadir_camera(0.0, -20.0, size=(48, 32), fov=100.0, altitude=3000e3)  # the limb too
    image = r.render(cam, WHEN, sun=SUN_OVER_0_0, as_tensor=True).clone()
    alpha = torch.zeros(image.shape[:2], device=image.device)
    alpha[10:20, 12:30] = 1.0
    image[10:20, 12:30] *= 3.0
    view = r.view(cam, WHEN, SUN_OVER_0_0)
    v, u = np.mgrid[:32, :48] + 0.5
    rays = pixel_rays(view["frame_from_optical"].cpu(), torch.as_tensor(np.array(cam.K)),
                      torch.as_tensor(u.ravel()), torch.as_tensor(v.ravel()))  # fmt: skip
    origin, off = view["origin"].cpu(), alpha.cpu().numpy().ravel() <= 0.5
    hit, d = ray_sphere(origin, rays)
    air, _ = ray_sphere(origin, rays, EARTH_RADIUS + r.atmosphere.top)
    p = origin + d[:, None] * rays
    cosine = ((p / p.norm(dim=1, keepdim=True)) @ view["sun"].cpu()).numpy()
    ground, air = hit.numpy() & off, (air & ~hit).numpy() & off
    lum = image.cpu().numpy().reshape(-1, 3) @ look.LUMA
    assert ground.sum() > 500 and air.sum() > 20
    expected = look.sequence_white(lum[ground], float(cosine[ground].clip(0).mean()), lum[~off],
                                   r.camera_model.k_luminance, lum[air])  # fmt: skip
    assert r.sequence_white(image, cam, WHEN, alpha, SUN_OVER_0_0) == pytest.approx(
        expected, rel=1e-5)  # fmt: skip
    finish = r.sequence_white_later(image, cam, WHEN, alpha, SUN_OVER_0_0)
    image.zero_()
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(finish).result() == pytest.approx(expected, rel=1e-5)


def test_clear_ocean_land_and_cloud_at_noon(cpu_renderer):
    r = cpu_renderer
    sea = r.render(nadir_camera(0.0, -20.0), WHEN, sun=SUN_OVER_0_0)
    land = r.render(nadir_camera(0.0, 20.0), WHEN, sun=SUN_OVER_0_0)
    cloud = r.render(nadir_camera(35.0, 0.0), WHEN, sun=SUN_OVER_0_0)
    for img in (sea, land, cloud):
        assert np.isfinite(img).all() and (img >= 0).all()
    k = np.array(r.camera_model.k)
    sea_m, land_m, cloud_m = (img.reshape(-1, 3).mean(0) / k for img in (sea, land, cloud))
    assert sea_m[2] > sea_m[0] and 0.03 < sea_m[2] < 0.2  # dark, blue: ocean plus haze
    assert land_m[0] > land_m[2] and land_m[1] > 0.1
    assert cloud_m[1] > 0.4 and cloud_m[1] > 2 * land_m[1]  # a thick cloud under a high Sun


def test_the_night_side_is_dark(cpu_renderer):
    night = cpu_renderer.render(nadir_camera(0.0, 180.0), WHEN, sun=SUN_OVER_0_0)
    assert night.max() < 1e-4


def test_space_is_black_and_the_sun_is_the_brightest(cpu_renderer):
    position = spherical_to_ecef(0.0, 0.0, 400e3)
    # looking away from the Earth, towards a Sun 90 deg from the local vertical
    cam = Camera.looking_at(position, position + np.array([0.0, 1.0, 0.0]), 33, 33, 3.0)
    sun = (0.0, 1.0, 0.0)
    img = cpu_renderer.render(cam, WHEN, sun=sun)
    lum = img @ np.array([0.2126, 0.7152, 0.0722])
    assert lum[16, 16] > 1e3  # the solar disc: ~1 / r^2 = 4.6e4 times k
    corners = lum[[0, 0, -1, -1], [0, -1, 0, -1]]
    assert corners.max() < 1e-6


def test_the_limb_glows_blue(cpu_renderer):
    position = spherical_to_ecef(0.0, 0.0, 400e3)
    dip = np.arccos(6378137.0 / (6378137.0 + 400e3))
    # looking eastwards along the horizon of a point lit from the zenith
    horizon = np.array([0.0, np.cos(dip), -np.sin(dip)])
    target = position + 1e6 * np.array([-np.sin(dip), np.cos(dip), 0.0])
    cam = Camera.looking_at(position, target, 16, 64, 4.0)
    img = cpu_renderer.render(cam, WHEN, sun=SUN_OVER_0_0)
    lum = img.mean(axis=1) @ np.array([0.2126, 0.7152, 0.0722])
    sky = img[: 8].reshape(-1, 3)
    assert lum[:8].max() < lum.max()  # the high sky darker than the limb
    rows = np.nonzero(lum > 1e-3)[0]
    assert len(rows) > 0
    glow = img[rows[0]].mean(0)
    assert glow[2] > glow[0]  # Rayleigh blue
    del horizon, sky


def test_supersampling_averages_the_sub_pixels(cpu_renderer):
    cam = nadir_camera(0.0, 20.0, size=(8, 8))
    one = cpu_renderer.render(cam, WHEN, sun=SUN_OVER_0_0)
    two = cpu_renderer.render(cam, WHEN, sun=SUN_OVER_0_0, supersample=2)
    assert np.allclose(one, two, rtol=0.05)  # a uniform land scene
    # the camera is left as it was (on the CPU its K shares memory with the renderer's): the
    # same render again is the same image
    k = np.array(cam.K)
    again = cpu_renderer.render(cam, WHEN, sun=SUN_OVER_0_0, supersample=2)
    assert np.array_equal(k, cam.K) and np.array_equal(two, again)


def test_the_patch_replaces_clouds_and_surface_in_its_box(tmp_path):
    # a clear patch over part of the cloud band, with a green surface
    h, w = 40, 40
    cv2.imwrite(str(tmp_path / "own.png"), np.zeros((h, w, 3), np.uint8))
    cv2.imwrite(str(tmp_path / "surface.png"), np.full((h, w, 3), (40, 140, 40), np.uint8))
    (tmp_path / "patch.json").write_text(json.dumps({
        "box_deg": {"lat_min": 30.0, "lat_max": 40.0, "lon_min": -5.0, "lon_max": 5.0},
        "deg_per_px": 0.25, "shape": [h, w]}))
    r = renderer(patch=tmp_path)
    inside = r.render(nadir_camera(35.0, 0.0, fov=4.0), WHEN, sun=SUN_OVER_0_0)
    outside = r.render(nadir_camera(35.0, 10.0, fov=4.0), WHEN, sun=SUN_OVER_0_0)
    k = np.array(r.camera_model.k)
    inside, outside = inside.reshape(-1, 3).mean(0) / k, outside.reshape(-1, 3).mean(0) / k
    assert outside[1] > 0.4  # the global cloud band
    assert inside[1] < 0.25 and inside[1] > inside[0] and inside[1] > inside[2]  # green ground


def test_multiple_scattering_brightens_the_sky():
    single = renderer(multiple=False)
    multiple = renderer(multiple=True)
    cam = nadir_camera(0.0, -20.0)
    a = single.render(cam, WHEN, sun=SUN_OVER_0_0).mean()
    b = multiple.render(cam, WHEN, sun=SUN_OVER_0_0).mean()
    assert b > a


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_gpu_and_cpu_agree(cpu_renderer):
    gpu = renderer("cuda")
    clear = nadir_camera(0.0, 20.0)  # no cloud: the same up to rounding
    a = cpu_renderer.render(clear, WHEN, sun=SUN_OVER_0_0)
    b = gpu.render(clear, WHEN, sun=SUN_OVER_0_0)
    assert np.allclose(a, b, rtol=1e-4, atol=1e-7)
    # through clouds the march's jitter comes from each device's random generator: the same
    # picture, another sampling noise
    cloud = nadir_camera(35.0, 0.0)
    a = cpu_renderer.render(cloud, WHEN, sun=SUN_OVER_0_0)
    b = gpu.render(cloud, WHEN, sun=SUN_OVER_0_0)
    assert np.allclose(a.mean((0, 1)), b.mean((0, 1)), rtol=5e-3)
    assert np.allclose(a, b, rtol=2e-2)


def test_composition_hdr_and_ldr():
    earth = np.full((4, 4, 3), 0.2, np.float32)
    target = np.zeros((4, 4, 3), np.float32)
    alpha = np.zeros((4, 4), np.float32)
    target[1, 1], alpha[1, 1] = 3.0, 1.0
    out = composite_hdr(earth, target, alpha)
    assert np.allclose(out[1, 1], 3.0) and np.allclose(out[0, 0], 0.2)
    srgb = np.full((4, 4, 3), 90, np.uint8)
    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[2, 2] = (200, 10, 10, 255)
    rgba[3, 3] = (200, 10, 10, 128)
    mixed = composite_ldr(srgb, rgba)
    assert (mixed[2, 2] == (200, 10, 10)).all() and (mixed[0, 0] == 90).all()
    assert 90 < mixed[3, 3, 0] < 200


def test_profile_integral_is_the_integral_of_the_profile():
    x = torch.linspace(0, 1, 20001, dtype=torch.float64)
    p = profile(x, 0.15, 0.3)
    integral = torch.cumsum(p, 0) * (x[1] - x[0])
    assert torch.allclose(profile_integral(x, 0.15, 0.3), integral, atol=2e-4)
    assert float(profile_integral(torch.tensor([1.0]), 0.15, 0.3)) == pytest.approx(1 - 0.225)


def test_the_renderer_balances_per_image_when_asked(cpu_renderer):
    auto = EarthRenderer.from_parts(cpu_renderer.globe, None, cpu_renderer.atmosphere,
                                    CameraModel(white_balance="auto"))  # fmt: skip
    cam = nadir_camera(0.0, -20.0)  # the blue ocean
    radiance = auto.render(cam, WHEN, sun=SUN_OVER_0_0)
    gains = auto.balance(radiance)
    assert gains != cpu_renderer.balance(radiance)  # per image, not daylight
    assert gains[2] < 1.0 < gains[0]  # a blue scene: blue lowered, red raised
    balanced = np.median(radiance.reshape(-1, 3), axis=0) * np.array(gains)
    assert np.allclose(balanced, balanced[1], rtol=0.05)  # the scene made (nearly) neutral
    assert auto.to_srgb(radiance, cam, WHEN, sun=SUN_OVER_0_0).shape == radiance.shape


def _grey_airless_earth(shape="sphere"):
    """A renderer of a uniform grey Earth (linear albedo 0.30), no air, no clouds; k = 1."""
    air = {"rayleigh_scattering": [0, 0, 0], "mie_scattering": 0.0, "mie_extinction": 0.0,
           "aerosol_background_scattering": 0.0, "ozone_absorption": [0, 0, 0],
           "multiple_scattering": False, "steps": 2, "sun_steps": 2}  # fmt: skip
    atm = Atmosphere(air, "cpu")
    grey = np.full((90, 180, 3), 149, np.uint8)
    ground = Texture.from_srgb(grey, "cpu")
    own = torch.zeros((90, 180, 3))
    globe = Globe(ground, own, torch.zeros((90, 180), dtype=torch.uint8), 2000.0, atm,
                  {"volume_steps": 4})  # fmt: skip
    albedo = (149 / 255 + 0.055) ** 2.4 / 1.055**2.4
    return EarthRenderer.from_parts(globe, None, atm, CameraModel(k_rgb=(1.0, 1.0, 1.0)),
                                    shape=shape), albedo  # fmt: skip


def _map_irradiance(env, normal):
    """Irradiance on a plate of unit `normal` (map axes) from an environment map."""
    import math as m

    from orbital_worlds.frames import latlong_directions

    height, width = env.shape[:2]
    d = latlong_directions(width)
    el = m.pi / 2 - (np.arange(height) + 0.5) * m.pi / height
    d_omega = (m.pi / height) * (2 * m.pi / width) * np.cos(el)[:, None, None]
    return (env * np.clip(d @ np.asarray(normal, float), 0, None)[..., None] * d_omega).sum((0, 1))


def _sphere_irradiance(observer, sun, normal, albedo, radius=6378137.0, n=1500):
    """Irradiance on a plate of unit `normal` at `observer` (m) from a Lambertian sphere of
    `albedo` lit by a unit irradiance from `sun` (radiance albedo cos / pi x pi = albedo cos with
    k = 1, the Sun at 1 AU), by a direct quadrature over the sphere's visible cap."""
    import math as m

    o = np.asarray(observer, float)
    dist_o = np.linalg.norm(o)
    zenith = o / dist_o
    a = np.cross(zenith, [0.0, 0.0, 1.0] if abs(zenith[2]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(zenith, a)
    cap = m.acos(radius / dist_o)
    psi = (np.arange(n) + 0.5) * cap / n
    phi = (np.arange(2 * n) + 0.5) * m.pi / n
    pp, ff = np.meshgrid(psi, phi, indexing="ij")
    up = (np.cos(pp)[..., None] * zenith + np.sin(pp)[..., None]
          * (np.cos(ff)[..., None] * a + np.sin(ff)[..., None] * b))  # fmt: skip
    to = radius * up - o
    dist = np.linalg.norm(to, axis=-1)
    ray = to / dist[..., None]
    radiance = albedo * np.clip(up @ np.asarray(sun, float), 0, None)
    cos_surface = np.clip(-(ray * up).sum(-1), 0, None)
    cos_plate = np.clip(ray @ np.asarray(normal, float), 0, None)
    area = radius * radius * np.sin(pp) * (cap / n) * (m.pi / n)
    return float((radiance * cos_surface * cos_plate / dist**2 * area).sum())


def test_the_environment_map_gives_the_earth_irradiance_of_a_lambertian_sphere():
    # the Sun over the sub-point of an observer at 400 km: the irradiance on a plate facing the
    # Earth, summed over the environment map, against a direct quadrature over the sphere
    r, albedo = _grey_airless_earth()
    position = spherical_to_ecef(0.0, 0.0, 400e3)
    axes = np.eye(3)[:, [1, 2, 0]]  # the map's +Z (top) along ECEF +X (up)
    env = r.environment(position, WHEN, axes=axes, width=512, sun=SUN_OVER_0_0)
    e_map = _map_irradiance(env, [0.0, 0.0, -1.0])[1]
    e_ref = _sphere_irradiance(position, SUN_OVER_0_0, axes @ [0.0, 0.0, -1.0], albedo)
    e_ref *= sun_irradiance(WHEN)  # the Sun on the date (1.0037 AU)
    assert e_map == pytest.approx(e_ref, rel=0.005)
    assert env[:100].max() < 1e-6  # space above: black


def test_the_environment_map_points_each_part_of_the_earth_where_it_is():
    # the Sun 45 deg from the observer's zenith towards the north-east: plates facing east,
    # west, north, south and down see different shares of the lit Earth (a rotation or a
    # mirror of the map would swap them), against the direct quadrature; the map's axes the
    # local east, north, up
    import math as m

    r, albedo = _grey_airless_earth()
    position = spherical_to_ecef(0.0, 0.0, 400e3)
    east, north, up = np.eye(3)[:, 1], np.eye(3)[:, 2], np.eye(3)[:, 0]
    sun = m.cos(m.radians(45)) * up + m.sin(m.radians(45)) * (0.8 * east + 0.6 * north)
    axes = np.stack([east, north, up], axis=1)
    env = r.environment(position, WHEN, axes=axes, width=512, sun=sun)
    seen = {}
    for name, normal in (("east", [1, 0, 0]), ("west", [-1, 0, 0]), ("north", [0, 1, 0]),
                         ("south", [0, -1, 0]), ("down", [0, 0, -1])):  # fmt: skip
        normal = np.asarray(normal, float)
        e_map = _map_irradiance(env, normal)[1]
        e_ref = _sphere_irradiance(position, sun, axes @ normal, albedo) * sun_irradiance(WHEN)
        assert e_map == pytest.approx(e_ref, rel=0.01), name
        seen[name] = e_map
    assert seen["east"] > 1.1 * seen["west"] and seen["north"] > 1.05 * seen["south"]


def test_the_environment_map_leaves_out_the_solar_disc():
    # the Sun exactly on a pixel centre of the map, above the Earth's horizon: that pixel,
    # with no air, is black (the Sun is a light of the scene, not of its dome)
    from orbital_worlds.frames import latlong_directions

    r, _ = _grey_airless_earth()
    position = spherical_to_ecef(0.0, 0.0, 400e3)
    sun = latlong_directions(512)[100, 300]  # elevation 19 deg, towards +X (away from Earth)
    env = r.environment(position, WHEN, width=512, sun=sun)
    assert env[100, 300].max() < 1e-6 and env[90:110, 290:310].max() < 1e-6


def test_the_environment_map_at_night_holds_the_city_lights():
    # the Sun behind the Earth, lights at their saturation everywhere: a plate facing the Earth
    # receives pi L (R / (R + h))^2 from the uniformly glowing cap of radiance L
    from orbital_worlds.globe import empty_pyramid, fill_pyramid
    from orbital_worlds.render import NIGHT_LIGHTS_COLOUR, NIGHT_LIGHTS_RADIANCE

    r, _ = _grey_airless_earth()
    atlas, levels = empty_pyramid(90, 180, torch.float32, "cpu", channels=1)
    atlas[: 90 * 180, 0] = 1.0
    r.globe.lights = Texture(fill_pyramid(atlas, levels), levels)
    h = 400e3
    position = spherical_to_ecef(0.0, 0.0, h)
    axes = np.eye(3)[:, [1, 2, 0]]
    env = r.environment(position, WHEN, axes=axes, width=512, sun=(-1.0, 0.0, 0.0))
    e_map = _map_irradiance(env, [0.0, 0.0, -1.0])
    lum = r.camera_model.k_luminance
    radiance = NIGHT_LIGHTS_RADIANCE * lum * np.array(NIGHT_LIGHTS_COLOUR)
    expected = np.pi * radiance * (6378137.0 / (6378137.0 + h)) ** 2
    assert e_map == pytest.approx(expected, rel=0.01)
    dark = r.environment(position, WHEN, axes=axes, width=512, sun=(-1.0, 0.0, 0.0), night=False)
    assert dark.max() < 1e-12  # without the night side: black


def test_the_ground_is_where_its_geodetic_coordinates_say():
    # a texture bright south of 45 deg geodetic latitude, dark north of it; a camera 400 km
    # over (45 N, 10 E) looking down with a 1 deg field (~7 km): on the WGS84 ellipsoid the
    # edge crosses the image; on the sphere it is ~0.19 deg (~21 km) away, out of the image
    rows = 3600
    lat = 90 - (np.arange(rows) + 0.5) * 180 / rows
    image = np.where((lat < 45.0)[:, None, None], 200, 20).astype(np.uint8)
    image = np.broadcast_to(image, (rows, 8, 3)).copy()
    air = {"multiple_scattering": False, "steps": 2, "sun_steps": 2}
    camera = Camera.over(45.0, 10.0, 400e3, 45.0005, 10.0, 32, 32, 1.0)
    fractions = {}
    for shape in ("wgs84", "sphere"):
        atm = Atmosphere(air, "cpu")
        ground = Texture.from_srgb(image, "cpu")
        own = torch.zeros((rows, 8, 3))
        globe = Globe(ground, own, torch.zeros((rows, 8), dtype=torch.uint8), 2000.0, atm,
                      {"volume_steps": 2})  # fmt: skip
        r = EarthRenderer.from_parts(globe, None, atm, shape=shape)
        lum = r.render(camera, WHEN, sun=(0.7, 0.1, 0.7)) @ np.array([0.2126, 0.7152, 0.0722])
        bright = lum > 0.5 * (lum.max() + lum.min())
        fractions[shape] = (float(lum.max() / lum.min()), float(bright.mean()))
    assert fractions["wgs84"][0] > 3 and 0.3 < fractions["wgs84"][1] < 0.7  # the edge, centred
    assert fractions["sphere"][0] < 1.2  # one side of the edge only


def test_the_sunlit_earth_follows_the_earth_sun_distance_and_the_night_does_not():
    # the units are set at 1 AU: on 2026-01-03 (perihelion, 0.9833 AU) the sunlit ground is
    # (1.0167 / 0.9833)^2 = 6.9 % brighter than on 2026-07-06 (aphelion); with the Sun given as
    # a direction the rest of the scene is the same on both dates
    atm = Atmosphere({"multiple_scattering": False, "steps": 8, "sun_steps": 4}, "cpu")
    r = EarthRenderer.from_parts(synthetic_globe(atm), None, atm, shape="sphere")
    cam = nadir_camera(0.0, 20.0, spherical=True)
    near, far = "2026-01-03T12:00:00Z", "2026-07-06T12:00:00Z"
    day = [r.render(cam, w, sun=(0.9, 0.3, 0.1), night=False) for w in (near, far)]
    ratio = float(day[0].mean() / day[1].mean())
    assert ratio == pytest.approx(sun_irradiance(near) / sun_irradiance(far), rel=1e-5)
    assert 1.068 < ratio < 1.071
    night = [r.render(cam, w, sun=(-1.0, 0.0, 0.0)) for w in (near, far)]
    assert float(night[0].mean() / night[1].mean()) == pytest.approx(1.0, abs=1e-6)


def test_the_night_side_lights_and_airglow():
    from orbital_worlds.globe import empty_pyramid, fill_pyramid
    from orbital_worlds.render import AIRGLOW_ZENITH, NIGHT_LIGHTS_RADIANCE

    atm = Atmosphere({"multiple_scattering": False, "steps": 8, "sun_steps": 4}, "cpu")
    globe = synthetic_globe(atm)
    # lights at saturation everywhere east of 0 E (the land)
    atlas, levels = empty_pyramid(90, 180, torch.float32, "cpu", channels=1)
    level0 = torch.zeros((90, 180))
    level0[:, 90:] = 1.0
    atlas[: 90 * 180, 0] = level0.reshape(-1)
    globe.lights = Texture(fill_pyramid(atlas, levels), levels)
    r = EarthRenderer.from_parts(globe, None, atm, CameraModel(k_rgb=(1.0, 1.0, 1.0)),
                                 shape="sphere")  # fmt: skip
    night_sun = (-1.0, 0.0, 0.0)  # the Sun over 0 N 180 E: midnight at 0 E
    land = r.render(nadir_camera(0.0, 20.0, spherical=True), WHEN, sun=night_sun)
    sea = r.render(nadir_camera(0.0, -20.0, spherical=True), WHEN, sun=night_sun)
    lum = np.array([0.2126, 0.7152, 0.0722])
    # the lights through the night air (transmission ~0.8 at nadir), the airglow above both
    assert 0.6 * NIGHT_LIGHTS_RADIANCE < float((land @ lum).mean()) < 1.05 * NIGHT_LIGHTS_RADIANCE
    assert float((sea @ lum).mean()) == pytest.approx(AIRGLOW_ZENITH, rel=0.1)
    # the airglow seen edge-on at the limb: tens of times its zenith radiance
    position = spherical_to_ecef(0.0, -20.0, 400e3)
    dip = np.arccos(6378137.0 / (6378137.0 + 400e3))
    tangent = 6378137.0 + 95e3
    down = np.arccos(tangent / (6378137.0 + 400e3)) - dip  # the ray grazing 95 km
    east = np.array([-np.sin(np.radians(-20)), np.cos(np.radians(-20)), 0.0])
    up = position / np.linalg.norm(position)
    look = np.cos(dip + down) * east - np.sin(dip + down) * up
    cam = Camera.looking_at(position, position + 1e6 * look, 8, 8, 0.05, up=up)
    limb = r.render(cam, WHEN, sun=night_sun)
    assert float((limb @ lum).mean()) > 20 * AIRGLOW_ZENITH


def test_the_geodetic_latitude_stays_at_its_pole_in_float32():
    import math

    import torch

    from orbital_worlds._core import POLAR_RADIUS, earth_shape, geodetic
    from orbital_worlds.frames import EARTH_RADIUS

    beta = torch.arcsin(torch.tensor([1.0, -1.0, 0.999999, 0.5], dtype=torch.float32))
    with earth_shape(EARTH_RADIUS / POLAR_RADIUS):
        phi = geodetic(beta)
    assert float(phi[0]) == pytest.approx(math.pi / 2, abs=1e-6)
    assert float(phi[1]) == pytest.approx(-math.pi / 2, abs=1e-6)
    assert float(phi[2]) > 1.5 and float(phi[3]) > 0.5


def test_the_airglow_colours_are_their_lines_brought_into_the_gamut():
    # each airglow colour: its spectral line in linear sRGB, mixed with white until no channel
    # is negative (the hue kept), luminance 1
    from orbital_worlds.radiometry import LUMA, XYZ_TO_SRGB, cie1931
    from orbital_worlds.render import AIRGLOW_COLOUR, AIRGLOW_RED_COLOUR

    for wavelength, colour in ((557.7, AIRGLOW_COLOUR), (630.0, AIRGLOW_RED_COLOUR)):
        line = XYZ_TO_SRGB @ cie1931(np.array([wavelength]))[0]
        line = line / (LUMA @ line)
        x = 1.0 / (1.0 - line.min())  # the share of the line: its lowest channel reaches zero
        expected = x * line + (1 - x)
        assert np.allclose(colour, expected, atol=2e-3), wavelength
        assert float(LUMA @ np.array(colour)) == pytest.approx(1.0, abs=2e-3)


def test_the_march_shell_of_a_ray_reaches_a_lone_tower_near_its_path():
    # low clouds everywhere (1 km) and one 12 km tower: a grazing ray passing over the tower
    # marches up to it; a ray far from it marches only through a low shell
    from orbital_worlds._core import EARTH_RADIUS
    from orbital_worlds.clouds import _shell

    atm = Atmosphere(device="cpu")
    grey = np.full((90, 180, 3), 149, np.uint8)
    own = torch.full((90, 180, 3), 0.3)
    alpha = torch.full((90, 180), 255, dtype=torch.uint8)
    top = torch.full((180, 360), 1000.0)
    top[88:92, 178:182] = 12000.0  # ~1 deg wide at 0 N 0 E (the map's centre)
    thick = torch.full((180, 360), 500.0)
    thick[88:92, 178:182] = 8000.0
    globe = Globe(Texture.from_srgb(grey, "cpu"), own, alpha, top, atm, {"volume_steps": 4},
                  thick=thick)  # fmt: skip
    turn32 = torch.eye(3)
    o_lon = np.radians(-20.0)  # the camera 400 km up over 20 W, the tower at 0 E
    origin = torch.tensor((EARTH_RADIUS + 400e3) * np.array([np.cos(o_lon), np.sin(o_lon), 0.0]),
                          dtype=torch.float64)  # fmt: skip
    rays = []
    for target_lon in (0.0, -10.0):  # towards a point 5 km up over the tower / far from it
        lon = np.radians(target_lon)
        p = (EARTH_RADIUS + 5e3) * np.array([np.cos(lon), np.sin(lon), 0.0])
        d = p - origin.numpy()
        rays.append(d / np.linalg.norm(d))
    rays = torch.tensor(np.array(rays), dtype=torch.float64)
    big = EARTH_RADIUS + 14e3
    b = rays @ origin
    root = torch.sqrt(b * b - (origin @ origin - big * big))
    start, stop = torch.clamp(-b - root, min=0.0), -b + root
    ground = b * b - (origin @ origin - EARTH_RADIUS**2)  # the march stops at the ground
    stop = torch.where(ground > 0, -b - torch.sqrt(torch.clamp(ground, min=0.0)), stop)
    s0, s1 = _shell(globe, None, origin, rays, start, stop, turn32)
    reach = lambda d, k: float(torch.linalg.norm(origin + d[k] * rays[k]) - EARTH_RADIUS)  # noqa: E731
    assert reach(s0, 0) > 12e3  # the tower's top is inside the span
    assert reach(s0, 1) < 3e3  # far from it, a low shell
    assert float(s1[1]) <= float(stop[1]) + 1e-6


def test_the_multiple_scattering_ground_is_the_local_one():
    # a dark sea in the west half, a bright desert in the east half, a cloud deck of own
    # reflectance 0.5 over the desert's northern half
    from orbital_worlds.globe import ms_albedo_map

    h, w = 64, 128
    image = np.zeros((h, w, 3), np.uint8)
    image[:, : w // 2] = 60  # sRGB 60: linear ~0.045
    image[:, w // 2 :] = 150  # linear ~0.305
    ground = Texture.from_srgb(image, "cpu")
    own = torch.zeros((h, w, 3))
    own[: h // 2, w // 2 :] = 0.5
    albedo = ms_albedo_map(ground, own, 2)  # cells of 4 x 4 texels
    assert albedo.shape == (3, 16, 32)
    sea, desert = float(albedo[0, 12, 4]), float(albedo[0, 12, 28])
    cloud = float(albedo[0, 4, 28])
    assert sea == pytest.approx(0.045, abs=0.005) and desert == pytest.approx(0.305, abs=0.01)
    assert cloud == pytest.approx(0.5 + 0.5 * desert, rel=1e-4)


def test_the_memory_plan_degrades_in_order_and_fits_its_budget(tmp_path):
    from orbital_worlds import memory

    globe, patch = tmp_path / "globe", tmp_path / "patch"
    globe.mkdir()
    patch.mkdir()
    (globe / "globe.json").write_text(json.dumps({"shape": [7680, 15360]}))
    (patch / "patch.json").write_text(json.dumps({"shape": [6656, 7680]}))
    seen = []
    for budget in (14.0, 6.0, 4.0, 3.0, 2.5):
        p = memory.plan(budget, globe, patch)
        seen.append((p["texture_bits"], p["reduce"]))
        assert p["peak_gb"] <= budget * memory.HEADROOM
        assert memory.CHUNK_MIN <= p["chunk"] <= memory.CHUNK_MAX
    # the measured plans of the 15360 x 7680 layer and the 51 Mpx patch (RTX 5080)
    assert seen == [(16, 1), (16, 1), (8, 1), (8, 2), (8, 4)]
    assert memory.plan(14.0, globe, patch)["chunk"] == memory.CHUNK_MAX
    with pytest.raises(MemoryError):
        memory.plan(1.0, globe, patch)
    # fixed by the caller
    p = memory.plan(14.0, globe, patch, texture_bits=8, reduce=2, chunk=300_000)
    assert (p["texture_bits"], p["reduce"], p["chunk"]) == (8, 2, 300_000)


def test_8_bit_textures_hold_the_srgb_codes_and_their_pyramid():
    from orbital_worlds._core import texel_load, texel_store

    codes = torch.arange(256, dtype=torch.uint8)
    assert torch.equal(texel_store(texel_load(codes), torch.uint8), codes)  # exact round trip
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)
    half = Texture.from_srgb(image, "cpu", torch.float16)
    byte = Texture.from_srgb(image, "cpu", torch.uint8)
    assert byte.atlas.dtype == torch.uint8 and torch.equal(byte.levels, half.levels)
    o, h, w = (int(x) for x in byte.levels[0])
    assert np.array_equal(byte.atlas[: h * w].numpy().reshape(h, w, 3), image)  # level 0 as is
    a, b = texel_load(byte.atlas), half.atlas.float()
    assert float((a - b).abs().max()) < 0.01  # mips within an 8-bit sRGB step
    # a linear image builds the same pyramid
    v = np.arange(256) / 255
    lut = torch.tensor(np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4),
                       dtype=torch.float32)
    lin = Texture.from_linear(lut[torch.from_numpy(image).long()], "cpu", torch.float16)
    assert torch.allclose(lin.atlas.float(), half.atlas.float(), atol=1e-3)


def look_decode_table():
    from orbital_worlds._core import srgb_decode_table

    return srgb_decode_table()


def _tiled_folder(tmp, shift_deg=0.0):
    """A tiled product of 2 x 4 blocks of 16 px (90 deg, 5.625 deg a texel): block (r, c)'s
    own luminance r * 4 + c (in codes), a uniform eastward move of `shift_deg` (the source
    of each texel lies that far west)."""
    rows, cols, px = 2, 4, 16
    for r in range(rows):
        for c in range(cols):
            own = np.full((px, px, 3), 40 + 10 * (r * cols + c), np.uint8)
            own[:, :8] += 5  # a west half a little brighter: the move shows
            np.savez_compressed(tmp / f"b{r:03d}_{c:03d}.npz", own=own,
                                surface=np.full((px, px, 3), 60, np.uint8),
                                tops=np.full((px, px), 3000.0, np.float16),
                                thick=np.full((px, px), 1000.0, np.float16))  # fmt: skip
    (tmp / "index.json").write_text(json.dumps({
        "deg_per_px": 90.0 / px, "block_deg": 90.0, "block_px": px, "rows": rows,
        "cols": cols}))  # fmt: skip
    lat = np.arange(89.5, -90, -1.0, dtype=np.float32)
    lon = np.arange(-179.5, 180, 1.0, dtype=np.float32)
    np.savez(tmp / "advection.npz", lat=lat, lon=lon,
             src_lat=np.repeat(lat[:, None], len(lon), axis=1),
             src_lon=np.repeat(lon[None, :] - shift_deg, len(lat), axis=0))  # fmt: skip
    return tmp


def _needed_box_by_all_points(view, k, width, height, globe_texel_m, max_deg):
    """tiled.needed_box from the angles of every point, sorted by footprint."""
    from orbital_worlds._core import EARTH_RADIUS, SHAPE
    from orbital_worlds.tiled import _sample_rays

    rays = _sample_rays(tuple(map(tuple, k)), width, height, 48) @ view["frame_from_optical"].T
    rays = rays / np.linalg.norm(rays, axis=1)[:, None]
    origin = view["origin"]
    b = rays @ origin
    disc = b * b - (origin @ origin - EARTH_RADIUS**2)
    d = -b - np.sqrt(np.maximum(disc, 0.0))
    p = origin + d[:, None] * rays
    cosine = np.maximum(-(rays * p).sum(axis=1) / np.linalg.norm(p, axis=1), 0.05)
    footprint = d / k[0, 0] / np.sqrt(cosine)
    fine = (disc > 0) & (d > 0) & (footprint < globe_texel_m)
    if not fine.any():
        return None
    q = p[fine] @ view["turn"].T
    lat = np.arcsin(np.clip(q[:, 2] / np.linalg.norm(q, axis=1), -1, 1))
    lat = np.rad2deg(np.arctan2(SHAPE["stretch"] * np.sin(lat), np.cos(lat)))
    lon = np.rad2deg(np.arctan2(q[:, 1], q[:, 0]))
    first = np.argmin(footprint[fine])
    lon = lon[first] + ((lon - lon[first] + 180.0) % 360.0 - 180.0)
    keep = (abs(lat - lat[first]) <= max_deg / 2) & (abs(lon - lon[first]) <= max_deg / 2)
    return lat[keep].min(), lat[keep].max(), lon[keep].min(), lon[keep].max()


def test_the_box_a_view_needs_is_that_of_all_its_points():
    # needed_box takes the angles of the extreme points alone where they tell the box: the poles
    # in view, the antimeridian and boxes cut at the size included
    from orbital_worlds.tiled import needed_box

    rng = np.random.default_rng(11)
    cut = full = none = 0
    for i in range(600):
        lat, lon = np.degrees(np.arcsin(rng.uniform(-1, 1))), rng.uniform(-180, 180)
        ahead = rng.uniform(0, 25)
        cam = Camera.over(lat, lon, 10 ** rng.uniform(5.3, 6.5),
                          np.clip(lat + ahead * rng.uniform(-1, 1), -89.9, 89.9),
                          lon + ahead, 64, 36, rng.uniform(15, 80))  # fmt: skip
        position, rotation = cam.in_ecef(as_utc("2026-09-22T12:00:00Z"))
        # (the renderer's view: z stretched by the Earth's shape, its axes no rotation)
        shape = np.diag([1.0, 1.0, 1.0 if i % 2 else 1.0033640898209764])
        view = {"origin": shape @ position, "frame_from_optical": shape @ rotation,
                "turn": np.eye(3)}  # fmt: skip
        k = np.asarray(cam.K, np.float64)
        size = rng.uniform(4, 40)
        texel = 10 ** rng.uniform(3.5, 5)
        a = needed_box(view, k, 64, 36, texel, size)
        b = _needed_box_by_all_points(view, k, 64, 36, texel, size)
        if b is None:
            assert a is None
            none += 1
            continue
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
        whole = _needed_box_by_all_points(view, k, 64, 36, texel, 360.0)
        full += whole == b
        cut += whole != b
    assert min(cut, full) > 100 and none > 5


def test_a_tiled_product_assembles_and_moves_its_blocks(tmp_path):
    from orbital_worlds.tiled import TiledLayer

    atm = Atmosphere({"multiple_scattering": False, "steps": 8}, "cpu")
    still = TiledLayer(_tiled_folder(tmp_path), atm, 0.85)
    a = still.assemble(0, 1, 3, 4)  # past the antimeridian: columns 3 and 0
    assert a["own"].shape == (32, 32, 3)
    assert a["own"][0, 20, 0] == 40 + 10 * 0 + 5 and a["own"][20, 0, 0] == 40 + 10 * 7 + 5
    patch = still.patch_for(-80.0, 80.0, 100.0, 200.0)  # blocks 0-1 x 3-4
    assert patch.cover.shape == (32, 32)
    assert float(patch.lon0) == pytest.approx(math.radians(90.0)) and float(
        patch.span) == pytest.approx(math.radians(180.0))
    # moved one texel east: each texel reads the one west of it, the block's colour carried
    (tmp_path / "moved").mkdir()
    moved = TiledLayer(_tiled_folder(tmp_path / "moved", 5.625), atm, 0.85)
    m = moved._moved(moved.assemble(0, 0, 0, 1), (0.0, 90.0, -180.0), ((0, 16), (16, 32)), "cpu")
    lut = torch.tensor(look_decode_table())
    expect = lut[torch.as_tensor(still.assemble(0, 0, 0, 1)["own"][:, 15:31].astype(np.int64))]
    assert torch.allclose(m["own"], expect, atol=1e-4)
    # a prefetch's patch (its blocks read by fewer threads) is the same patch
    again = still.patch_for(-80.0, 80.0, 100.0, 200.0, background=True)
    assert all(torch.equal(x, y) for x, y in zip(again, patch, strict=True)
               if isinstance(x, torch.Tensor))  # fmt: skip


@pytest.mark.parametrize("joined", [False, True])
def test_a_patch_reads_again_only_the_blocks_its_neighbour_did_not_have(tmp_path, joined,
                                                                        monkeypatch):  # fmt: skip
    # a cache smaller than a patch gave each block up before the next patch asked for it
    from orbital_worlds import tiled

    atm = Atmosphere({"multiple_scattering": False, "steps": 8}, "cpu")
    layer = tiled.TiledLayer(_tiled_folder(tmp_path), atm, 0.85, cache_blocks=2)
    read, load = [], tiled.load_npz
    monkeypatch.setattr(tiled, "load_npz", lambda p, *a: read.append(p.name) or load(p, *a))
    how = ("cpu",) if joined else ()
    take = layer.blocks_on if joined else layer.assemble
    take(0, 1, 0, 2, *how)  # 6 of the 8 blocks
    assert len(read) == 6 and len(layer.cache) == 6
    read.clear()
    own = np.asarray(take(0, 1, 1, 3, *how)["own"])
    assert sorted(read) == ["b000_003.npz", "b001_003.npz"] and len(layer.cache) == 6
    assert own.shape == (32, 48, 3) and own[0, 40, 0] == 40 + 10 * 3 + 5 - 5 * (40 % 16 >= 8)
    take(0, 0, 0, 0, *how)  # and what a wide patch took goes back with a small one
    assert len(layer.cache) == 2


def test_tiled_clouds_move_by_whole_texels_unless_bilinear(tmp_path):
    # a move of 1.4 texels east: "nearest" (default) reads the texel one west, the colours
    # unmixed; "bilinear" mixes the two texels 1 and 2 west (the earlier blur of the clouds)
    from orbital_worlds.tiled import TiledLayer

    folder = _tiled_folder(tmp_path, 1.4 * 5.625)
    lut = torch.tensor(look_decode_table())
    for mode in ("nearest", "bilinear"):
        atm = Atmosphere({"multiple_scattering": False, "steps": 8, "cloud_advection": mode},
                         "cpu")  # fmt: skip
        layer = TiledLayer(folder, atm, 0.85)
        source = layer.assemble(0, 0, 0, 1)
        m = layer._moved(source, (0.0, 90.0, -180.0), ((0, 16), (16, 32)), "cpu")["own"]
        lin = lut[torch.as_tensor(source["own"].astype(np.int64))]
        one, two = lin[:, 15:31], lin[:, 14:30]
        if mode == "nearest":
            assert torch.allclose(m, one, atol=1e-4)
        else:
            assert torch.allclose(m, 0.6 * one + 0.4 * two, atol=2e-3)
    with pytest.raises(ValueError):
        Atmosphere({"cloud_advection": "cubic"}, "cpu")


def test_npz_files_read_as_numpy_reads_them(tmp_path):
    from orbital_worlds.tiled import load_npz

    rng = np.random.default_rng(0)
    arrays = {"own": rng.integers(0, 255, (5, 7, 3), np.uint8),
              "tops": rng.random((6, 4)).astype(np.float16), "mask": rng.random(9) > 0.5,
              "big": rng.random((3, 4)).astype(">f8"), "scalar": np.array(2.5),
              "empty": np.zeros((0, 3), np.float32),
              "fortran": np.asfortranarray(rng.random((4, 5)).astype(np.float32))}  # fmt: skip
    for save in (np.savez, np.savez_compressed):
        path = tmp_path / f"{save.__name__}.npz"
        save(path, **arrays)
        with np.load(path) as z:
            want = {k: z[k] for k in z.files}
        for names in (None, ("tops", "absent", "own")):
            got = load_npz(path, names)
            ref = want if names is None else {k: want[k] for k in names if k in want}
            assert list(got) == list(ref)
            for k, v in ref.items():
                g = got[k]
                assert g.dtype == v.dtype and g.shape == v.shape and g.strides == v.strides
                assert g.flags.writeable and np.array_equal(g, v) and g.tobytes() == v.tobytes()


def test_a_product_on_a_network_path_is_prefetched_by_more_readers():
    from orbital_worlds.tiled import BACKGROUND_READERS, BACKGROUND_READERS_REMOTE, _remote

    assert BACKGROUND_READERS_REMOTE > BACKGROUND_READERS
    for remote in (r"\\wsl.localhost\Ubuntu-24.04\home\me\tiles", "//server/share/tiles"):
        assert _remote(remote)
    for local in (r"C:\Users\me\tiles", "/home/me/tiles", "tiles", "~/tiles"):
        assert not _remote(local)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_graphed_loops_match_direct_calls_and_reuse_their_graphs(monkeypatch):
    from orbital_worlds import _core

    monkeypatch.setenv("ORBITAL_WORLDS_COMPILE", "1")
    monkeypatch.setenv("ORBITAL_WORLDS_CUDA_GRAPHS", "1")
    _core.set_cuda_graphs(True)
    grid = torch.linspace(0, 1, 4096, device="cuda")  # a map: read where it lies

    def loop(x, w, sun, table):
        acc = torch.zeros_like(x)
        for i in range(8):
            acc = acc + torch.sin(x * (i + 1)) * w + sun[0] + table[i * 100]
        return (acc, acc.sum().reshape(1))

    g = _core.graphed(loop, rays=(0, 1))
    sun = torch.tensor([0.5, 0.0, 0.0], device="cuda")
    for n in (1500, 1530, 5000):
        x = torch.rand(n, device="cuda")
        w = torch.rand(n, device="cuda")
        out = g(x, w, sun, grid)
        ref = loop(x, w, sun, grid)
        assert out[0].shape == (n,) and torch.allclose(out[0], ref[0], atol=1e-6)
    assert g.captures == 2  # 1500 and 1530 share a padded size (1536)
    sun2 = torch.tensor([2.0, 0.0, 0.0], device="cuda")  # copied in: no new graph
    out = g(x, w, sun2, grid)
    assert torch.allclose(out[0], loop(x, w, sun2, grid)[0], atol=1e-6) and g.captures == 2
    alone = []  # captured with no other thread's work on the GPU: both locks held
    g = _core.graphed(lambda x: alone.append(_core.GPU_SHORT_LOCK.locked()) or (x + 1,), (0,))
    g(x)
    assert alone == [True, True] and not _core.GPU_SHORT_LOCK.locked()



@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_a_map_given_up_is_freed_once_its_graphs_are_dropped(monkeypatch):
    # a renderer that changes its tiled patch drops the graphs that read the old one: kept,
    # they held every patch given up (~1.3 GB each) until the server ran out of memory
    from orbital_worlds import _core

    monkeypatch.setenv("ORBITAL_WORLDS_COMPILE", "1")
    monkeypatch.setenv("ORBITAL_WORLDS_CUDA_GRAPHS", "1")
    _core.set_cuda_graphs(True)

    def loop(x, table):
        return (x * table[:1000].sum(),)

    g = _core.graphed(loop, rays=(0,))
    x = torch.rand(2000, device="cuda")
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    big = torch.ones(64 << 20, device="cuda")  # 256 MB: a patch's grid
    g(x, big)
    del big  # given up: only the graph holds it now
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - base > 200 << 20
    _core.drop_cuda_graphs()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - base < 32 << 20
    other = torch.full((64 << 20,), 2.0, device="cuda")  # the next patch: captured again
    assert torch.allclose(g(x, other)[0], loop(x, other)[0]) and g.captures == 2

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU (large maps)")
def test_the_cirrus_veil_is_a_function_of_the_place_not_of_the_patch():
    # two patches over the same ground (offset by 1536 texels) draw the same veil where they
    # overlap, away from their edges: a tiled product's patches replace each other unseen
    from orbital_worlds.patch import cirrus_veil

    atm = Atmosphere(device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(3)
    n = 6144
    coarse = torch.rand((1, 1, n // 256, n // 256), generator=gen, device="cuda")
    field = torch.nn.functional.interpolate(coarse, size=(n, n), mode="bicubic")[0, 0]
    mask = field > 0.55  # cirrus where the field is high
    r_own = (field * 6).clamp(0, 8)
    r_own = (0.15 * r_own / (2 + 0.15 * r_own)).half()  # the own reflectance of tau = field x 6
    veil_tau = (field - 0.4).clamp(min=0) * 2

    def veil(r0, c0, size=4608):
        part = (slice(r0, r0 + size), slice(c0, c0 + size))
        return cirrus_veil(atm, mask[part], r_own[part], veil_tau[part].clone(),
                           origin=(r0, c0)).float()

    a, b = veil(0, 0), veil(1536, 1536)
    # the overlap 1536..4608 of the global grid, its centre (1200 texels from both patches' edges)
    centre_a = a[2736:3408, 2736:3408]
    centre_b = b[1200:1872, 1200:1872]
    assert centre_a.mean() > 0.05  # there is a veil there
    assert (centre_a - centre_b).abs().mean() < 0.02 * centre_a.mean()


def test_a_need_no_patch_holds_is_not_assembled_again_every_frame():
    # the orbit target video's first frame: blocks of 4.5 deg, patches of 4 blocks (18 deg),
    # a need 16.8 deg tall straddling 5 blocks. No box holds it; the patch was assembled again
    # for every frame (~1.7 s each at 4096 px): now once, then kept, and nothing prefetched
    import types

    from orbital_worlds.render import EarthRenderer

    r = EarthRenderer.__new__(EarthRenderer)
    r.tiled = types.SimpleNamespace(block_deg=4.5, rows=40)
    r.tiled_deg, r.device = 18.0, torch.device("cpu")
    need = (23.888895298915397, 40.67354396088359, -118.10359850578755, -108.92494502214191)
    assert not EarthRenderer._covers(r._tiled_box_for(need), need)
    assembled = []
    r._tiled_need = lambda view, camera: need
    r._assemble = lambda box: assembled.append(box) or types.SimpleNamespace(focus=None)
    r.view = lambda camera, when, sun=None, host=False: None
    r.patch = r.tiled_box = r.tiled_pending = r.tiled_worker = None
    for _ in range(5):
        r._tiled_patch(None, None)
    r.prefetch(None, "2026-09-22T21:45:00Z")
    assert assembled == [r._tiled_box_for(need)] and r.tiled_pending is None


def _tiled_stub(events, handover=None):
    """An EarthRenderer of blocks of 4.5 deg and patches of 2 x 2 blocks on the CPU, without
    its products: its assemblies and the warp backend's releases recorded in `events`."""
    import types

    from orbital_worlds.render import EarthRenderer

    r = EarthRenderer.__new__(EarthRenderer)
    if handover is not None:
        r.handover = handover
    r.tiled = types.SimpleNamespace(block_deg=4.5, rows=40)
    r.tiled_deg, r.device = 9.0, torch.device("cpu")
    r.view = lambda camera, when, sun=None, host=False: None
    r.patch = r.tiled_box = r.tiled_pending = r.tiled_worker = None
    r._fast = types.SimpleNamespace(release_patch=lambda: events.append("release"))

    def assemble(box):
        events.append(("assemble", box, r.patch))  # (the patch held while it is assembled)
        return types.SimpleNamespace(focus=None)

    r._assemble = assemble
    return r


@pytest.mark.parametrize("handover", [None, "prefetch", "single"])
def test_a_single_patch_is_drawn_to_its_margin_and_given_up_before_the_next(handover):
    # a view moving east over a 2 x 2-block patch (its margin, a block a side). The patch
    # given up before the next is assembled (None in the renderer, the warp backend's
    # released), never two at once. Without a prefetch (the default when the renderer waits)
    # the next is assembled when the view leaves the patch's box; with a single patch only
    # when it leaves the margin too: one change instead of three here
    from orbital_worlds.render import EarthRenderer

    events = []
    r = _tiled_stub(events, handover)
    needs = [(10.0, 12.0, lon, lon + 2.0) for lon in np.arange(10.0, 25.0, 0.5)]
    for need in needs:
        r._tiled_need = lambda view, camera, need=need: need
        r._tiled_patch(None, None)  # (wait=True, render's of the torch backend)
    expected, box = [], None
    for need in needs:
        m = 4.5
        drawn = box if handover != "single" or box is None else (
            box[0] - m, box[1] + m, box[2] - m, box[3] + m)  # fmt: skip
        if not EarthRenderer._covers(drawn, need):
            box = r._tiled_box_for(need)
            expected.append(box)
    assert [e[1] for e in events if e != "release"] == expected
    assert len(expected) == (2 if handover == "single" else 4)
    assert all(e[2] is None for e in events if e != "release")  # given up before
    assert events[::2] == ["release"] * len(expected)  # released, then assembled
    assert r.tiled_pending is None and r.tiled_worker is None


def test_a_single_patch_prefetches_nothing():
    # with a single patch neither prefetch nor render's own prefetch start an assembly (a
    # renderer that prefetched would go on to look at the views it rendered: none here)
    events = []
    r = _tiled_stub(events, "single")
    r._tiled_need = lambda view, camera: (10.0, 12.0, 10.0, 12.0)
    r._tiled_patch(None, None)
    r._tiled_need = lambda view, camera: (10.0, 12.0, 40.0, 42.0)  # far beyond its margin
    r.prefetch(None, "2026-09-22T21:45:00Z")
    assert r._auto_prefetch(None, "2026-09-22T21:45:00Z", None, enabled=True) is None
    assert r.tiled_pending is None and r.tiled_worker is None
    assert len(events) == 2


def test_the_patch_handed_over_is_released_by_the_warp_backend_too():
    # the prefetch's handover: the patch assembled meanwhile taken, the one given up released
    # by the warp backend (its Patch and the last fill held it, and its memory with them)
    import types
    from concurrent.futures import Future

    events = []
    r = _tiled_stub(events)
    old, new = types.SimpleNamespace(focus=None), types.SimpleNamespace(focus=None)
    r.patch, r.tiled_box = old, (9.0, 18.0, 9.0, 18.0)
    done = Future()
    done.set_result((new, None))
    r.tiled_pending = ((9.0, 18.0, 22.5, 31.5), done)
    r._tiled_need = lambda view, camera: (10.0, 12.0, 28.0, 30.0)  # beyond the margin
    r._tiled_patch(None, None, wait=False)
    assert r.patch is new and r.tiled_box == (9.0, 18.0, 22.5, 31.5)
    assert r.tiled_pending is None and events == ["release"]


def test_the_handover_is_prefetch_or_single(monkeypatch):
    import orbital_worlds.render as render

    with pytest.raises(ValueError):
        EarthRenderer("no-globe", handover="double")
    monkeypatch.setattr(render, "load_globe", lambda path, atm, *args, **kwargs:
                        synthetic_globe(atm))  # fmt: skip
    assert EarthRenderer("globe", device="cpu").handover == "prefetch"
    assert EarthRenderer("globe", device="cpu", handover="single").handover == "single"


def test_a_patch_given_up_goes_back_to_the_gpu_before_the_next_and_its_temporaries_after(
        monkeypatch):  # fmt: skip
    # what a patch's memory goes back through on the GPU, in order: the renderer's and the warp
    # backend's references, the CUDA graphs', a cycle through a closure, the frames queued on it
    # and PyTorch's pool, before the next is assembled; then the assembly's temporaries. At a
    # prefetch's handover, the graphs, the warp backend and the pool. (The calls are checked
    # here, on the CPU; the memory itself was measured on the GPU)
    import types
    from concurrent.futures import Future

    import orbital_worlds.render as render

    events = []
    monkeypatch.setattr(render, "drop_cuda_graphs", lambda: events.append("graphs"))
    monkeypatch.setattr(render.gc, "collect", lambda *a: events.append("gc"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    r = _tiled_stub(events, "single")
    r.device = torch.device("cuda")  # (a device's type only: nothing allocated on it)
    r._tiled_need = lambda view, camera: (10.0, 12.0, 10.0, 12.0)
    r._tiled_patch(None, None)
    r._tiled_need = lambda view, camera: (10.0, 12.0, 40.0, 42.0)
    r._tiled_patch(None, None)
    give_up = ["release", "graphs", "gc", "sync", "empty"]
    assert [e if isinstance(e, str) else "assemble" for e in events] == (
        give_up + ["assemble", "sync", "empty"]) * 2  # fmt: skip
    events.clear()
    r = _tiled_stub(events)
    r.device = torch.device("cuda")
    r.patch, r.tiled_box = types.SimpleNamespace(focus=None), (9.0, 18.0, 9.0, 18.0)
    done = Future()
    done.set_result((types.SimpleNamespace(focus=None), None))
    r.tiled_pending = ((9.0, 18.0, 22.5, 31.5), done)
    r._tiled_need = lambda view, camera: (10.0, 12.0, 28.0, 30.0)
    r._tiled_patch(None, None, wait=False)
    assert events == ["graphs", "release", "empty"]


def test_a_renderer_of_parts_takes_prefetch_or_single_only():
    with pytest.raises(ValueError):
        EarthRenderer.from_parts(None, None, None, handover="double")


def _sun_over(lat, lon):
    la, lo = math.radians(lat), math.radians(lon)
    return (math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la))


def test_the_sun_glint_crosses_a_thick_cloud_as_a_direct_beam():
    """The glint is an image of the Sun: under a cloud of optical depth tau it passes with the
    direct transmittance exp(-(1 - f) tau (1 / mu0 + 1 / mu)), f = 0.60 the share of the scattering
    left within the glint's lobe, or exp(-tau (1 / mu0 + 1 / mu)) without it; not with the diffuse
    light's two-stream transmission (14 % of the clear glint under the synthetic band before).
    Clear, it is the Cox-Munk glint lit through the air and seen through it, as before."""

    def glint_of(lat, lon, forward=True):
        out = []
        for water in ({"max_red": 0.035, "blue_over_red": 1.2}, {"max_red": -1.0,
                                                                  "blue_over_red": 1.2}):
            atm = Atmosphere({"multiple_scattering": False, "steps": 8, "sun_steps": 8,
                              "water": water}, "cpu")  # fmt: skip
            globe = synthetic_globe(atm)
            assert abs(globe.glint_tau - 0.40) < 1e-9  # 1 - GLINT_FORWARD_SHARE
            if not forward:
                globe.glint_tau = 1.0
            r = EarthRenderer.from_parts(globe, None, atm, CameraModel())
            cam = nadir_camera(lat, lon, size=(4, 4), fov=0.5)
            out.append(r.render(cam, WHEN, sun=_sun_over(lat, lon)).reshape(-1, 3).mean(0))
        k = np.array(r.camera_model.k)
        return (out[0] - out[1]) / k, atm

    clear, atm = glint_of(0.0, -20.0)  # the ocean, no cloud
    cloudy, _ = glint_of(35.0, -20.0)  # under the band of thick cloud
    # clear: the Cox-Munk peak at the nadir (7 m/s) times pi, lit and seen through the air
    s2 = 0.003 + 0.00512 * 1.03 * 7.0
    peak = 0.02 / (4 * math.pi * s2)
    assert 0.6 * math.pi * peak < clear[1] < math.pi * peak
    assert cloudy.max() < 1e-5 * clear[1]  # 0.4 tau ~9 twice: ~1e-8
    beer, _ = glint_of(35.0, -20.0, forward=False)
    assert beer.max() < 1e-6 * clear[1]  # tau ~22 twice


def test_the_glint_is_weighted_by_the_texels_share_of_open_water(tmp_path):
    """With the product's fractions.png the glint is the open water's share of the texel's
    (a coast, a lake) instead of all or nothing from the albedo's colour; all water gives the
    albedo's own decision back, no water no glint."""
    from orbital_worlds.globe import _fractions_texture

    atm = Atmosphere({"multiple_scattering": False, "steps": 8, "sun_steps": 8}, "cpu")
    globe = synthetic_globe(atm)
    r = EarthRenderer.from_parts(globe, None, atm, CameraModel())
    cam = nadir_camera(0.0, -20.0, size=(4, 4), fov=0.5)  # the ocean, the Sun overhead
    sun = _sun_over(0.0, -20.0)
    legacy = r.render(cam, WHEN, sun=sun).reshape(-1, 3).mean(0)
    out = {}
    for share in (255, 128, 0):
        image = np.zeros((90, 180, 3), np.uint8)
        image[:, :90, 2] = share  # R (OpenCV's BGR): the open water's share, x 255
        cv2.imwrite(str(tmp_path / "fractions.png"), image)
        globe.fractions = _fractions_texture(tmp_path / "fractions.png", "cpu")
        out[share] = r.render(cam, WHEN, sun=sun).reshape(-1, 3).mean(0)
    globe.fractions = None
    assert np.allclose(out[255], legacy, rtol=2e-3)
    glint = out[255] - out[0]
    assert glint[1] > 0.5 * out[255][1]  # the glint dominates the nadir view of the sea
    assert np.allclose((out[128] - out[0]) / glint, 128 / 255, atol=0.01)


def test_the_lights_bspline_read_keeps_their_flux_and_draws_no_texel_square():
    # one lit texel among dark ones, magnified 64 times: bilinearly a pyramid with creases at
    # the texel centres (its second difference a spike there); with the cubic B-spline a smooth
    # bump of the same integral (the mean over the map is kept) and never negative
    from orbital_worlds._core import prefiltered

    height, width = 16, 32
    image = np.zeros((height, width, 1), np.float32)
    image[8, 10, 0] = 1.0
    tex = Texture.from_linear(image, "cpu", torch.float32)
    n = 64
    rows = (torch.arange(height * n, dtype=torch.float64) + 0.5) / n
    cols = (torch.arange(width * n, dtype=torch.float64) + 0.5) / n
    lat = (0.5 - rows / height) * math.pi
    lon = (cols / width - 0.5) * 2 * math.pi
    la, lo = torch.meshgrid(lat, lon, indexing="ij")
    la, lo = la.reshape(-1), lo.reshape(-1)
    foot = torch.zeros_like(la)
    reads = {}
    for name, bspline in (("bilinear", False), ("bspline", True)):
        v = prefiltered(la, lo, foot, tex.atlas, tex.levels, bspline)[0].double()
        reads[name] = v.reshape(height * n, width * n)
    for v in reads.values():  # the flux: one texel's worth over the map
        assert abs(float(v.mean()) * height * width - 1.0) < 1e-6
    assert float(reads["bspline"].min()) >= 0
    line = {k: v[8 * n + n // 2] for k, v in reads.items()}  # through the lit texel's row

    def crease(x):  # the largest second difference, in units of the peak / texel^2
        return float((x[2:] - 2 * x[1:-1] + x[:-2]).abs().max() * n * n / x.max())

    assert crease(line["bilinear"]) > 60  # the kink: ~2 n at the centre
    assert crease(line["bspline"]) < 4  # the B-spline's curvature: 2 / (2/3) at most


def test_the_cirrus_halo_stays_a_smooth_sheet_without_fibres():
    # the halo alone (no retrieved cirrus, no visible cirrus texels): the veil is the halo's
    # smooth sheet, no fibres nor frayed edges; on the retrieval's cirrus the fibres stay
    from orbital_worlds.patch import cirrus_veil

    atm = Atmosphere(device="cpu")
    n = 192
    y, x = torch.meshgrid(torch.arange(n, dtype=torch.float32),
                          torch.arange(n, dtype=torch.float32), indexing="ij")  # fmt: skip
    halo = 0.06 * torch.exp(-x / 60.0)  # decaying eastwards, smooth
    mask = torch.zeros((n, n), dtype=torch.bool)
    r_own = torch.zeros((n, n), dtype=torch.float16)
    none = torch.zeros((n, n))
    veil = cirrus_veil(atm, mask, r_own, (none, halo.clone())).float()
    # the halo itself, smoothed along the streaks (away from the edges, within 5 %)
    inner = (slice(40, -40), slice(40, -40))
    assert float(((veil - halo)[inner] / halo[inner]).abs().max()) < 0.05
    cirrus = 0.5 * (1 + torch.sin(y / 9.0)) * (1 + torch.sin(x / 13.0))
    fibrous = cirrus_veil(atm, mask, r_own, (cirrus, halo.clone())).float()
    rough = (fibrous[2:] - 2 * fibrous[1:-1] + fibrous[:-2]).abs().mean()
    assert float(rough) > 20 * float((veil[2:] - 2 * veil[1:-1] + veil[:-2]).abs().mean())
