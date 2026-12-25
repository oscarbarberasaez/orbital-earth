import math
from datetime import datetime, timezone

import numpy as np
import pytest

from orbital_worlds._core import EARTH_RADIUS
from orbital_worlds.frames import (
    USD_FROM_OPTICAL,
    Camera,
    ecef_to_spherical,
    eci_to_ecef,
    enu_axes,
    gmst,
    look_at,
    precession,
    spherical_to_ecef,
    sun_direction,
)


def noaa_subsolar(when):
    """Subsolar latitude and longitude (deg), NOAA's general solar position formulae: an
    independent reference (accuracy ~0.1 deg)."""
    day = when.timetuple().tm_yday
    hour = when.hour + when.minute / 60 + when.second / 3600
    g = 2 * math.pi / 365 * (day - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))  # fmt: skip
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g)
            - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
            - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))  # fmt: skip
    lon = -15.0 * (hour - 12 + eqtime / 60)
    return math.degrees(decl), (lon + 180) % 360 - 180


def test_gmst_at_the_j2000_epoch():
    when = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    assert math.degrees(gmst(when)) == pytest.approx(280.46061837, abs=1e-6)


@pytest.mark.parametrize("iso", ["2026-09-22T12:00:00", "2026-06-21T03:30:00",
                                 "2026-12-21T18:00:00", "2031-03-02T07:15:00"])
def test_the_subsolar_longitude_agrees_with_an_independent_formula(iso):
    # NOAA's equation of time is good to ~0.1 deg; its declination is not (0.44 deg off at
    # the September 2026 equinox), so the latitude is checked on published instants below
    when = datetime.fromisoformat(iso).replace(tzinfo=timezone.utc)
    lat, lon, _ = ecef_to_spherical(sun_direction(when) * EARTH_RADIUS)
    _, ref_lon = noaa_subsolar(when)
    assert (lon - ref_lon + 180) % 360 - 180 == pytest.approx(0.0, abs=0.2)


@pytest.mark.parametrize("iso, declination", [
    ("2026-03-20T14:46:00", 0.0), ("2026-06-21T08:24:00", 23.436),
    ("2026-09-23T00:05:00", 0.0), ("2026-12-21T20:50:00", -23.436)])  # fmt: skip
def test_the_declination_at_the_equinoxes_and_solstices_of_2026(iso, declination):
    # instants of the US Naval Observatory's tables (to the minute: < 0.007 deg near an
    # equinox, where the declination changes fastest)
    when = datetime.fromisoformat(iso).replace(tzinfo=timezone.utc)
    lat, _, _ = ecef_to_spherical(sun_direction(when) * EARTH_RADIUS)
    assert lat == pytest.approx(declination, abs=0.02)


def test_eci_to_ecef_is_a_rotation_and_precession_grows_with_time():
    when = datetime(2026, 9, 22, 12, tzinfo=timezone.utc)
    m = eci_to_ecef(when)
    assert np.allclose(m @ m.T, np.eye(3), atol=1e-12) and np.linalg.det(m) > 0
    assert np.allclose(precession(datetime(2000, 1, 1, 12, tzinfo=timezone.utc)), np.eye(3),
                       atol=1e-12)  # fmt: skip
    # ~50.3 arcsec per year of general precession: 26.7 years after J2000 ~0.37 deg
    p = precession(when)
    angle = math.degrees(math.acos(min(1.0, (np.trace(p) - 1) / 2)))
    assert 0.3 < angle < 0.45
    # the Sun's direction in ECI and ECEF agree through the transform
    assert np.allclose(m @ sun_direction(when, "eci"), sun_direction(when, "ecef"), atol=1e-9)


def test_look_at_puts_the_target_in_the_image_centre_and_up_above_it():
    position = spherical_to_ecef(10.0, 20.0, 500e3)
    target = spherical_to_ecef(12.0, 21.0)
    cam = Camera.looking_at(position, target, 640, 480, 60.0)
    seen = cam.rotation.T @ (target - position)
    u, v = (cam.K @ (seen / seen[2]))[:2]
    assert u == pytest.approx(320) and v == pytest.approx(240)
    # a point further from the Earth's centre along the local vertical is higher in the image
    above = target + 50e3 * target / np.linalg.norm(target)
    seen = cam.rotation.T @ (above - position)
    assert (cam.K @ (seen / seen[2]))[1] < 240
    assert np.allclose(cam.rotation.T @ cam.rotation, np.eye(3), atol=1e-12)


def test_a_usd_camera_looks_along_its_minus_z():
    # a USD camera at 1 km on +x of the stage looking back at the origin (its -Z along -x)
    m = np.eye(4)
    m[:3, :3] = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)  # columns: X, Y, Z axes
    m[:3, 3] = (1000.0, 0.0, 0.0)
    k = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    cam = Camera.from_usd(m, k, 640, 480)
    assert np.allclose(cam.rotation[:, 2], (-1, 0, 0))  # optical axis: USD -Z
    assert np.allclose(cam.rotation[:, 1], (0, 0, -1))  # image down: USD -Y
    assert np.allclose(USD_FROM_OPTICAL @ USD_FROM_OPTICAL, np.eye(3))
    with pytest.raises(ValueError):
        look_at((1.0, 0, 0), (2.0, 0, 0), up=(1.0, 0, 0))


def test_an_eci_camera_moves_with_the_earth_rotation():
    when = datetime(2026, 9, 22, 12, tzinfo=timezone.utc)
    cam = Camera.looking_at((7e6, 0, 0), (0, 0, 0), 64, 48, 30.0, up=(0, 0, 1), frame="eci")
    p, r = cam.in_ecef(when)
    m = eci_to_ecef(when)
    assert np.allclose(p, m @ cam.position) and np.allclose(r, m @ cam.rotation)


def test_geodetic_coordinates_round_trip_and_the_poles():
    from orbital_worlds._core import POLAR_RADIUS
    from orbital_worlds.frames import ecef_to_geodetic, geodetic_to_ecef

    assert np.allclose(geodetic_to_ecef(90.0, 0.0, 1000.0), (0, 0, POLAR_RADIUS + 1000.0),
                       atol=1e-6)  # fmt: skip
    assert np.allclose(geodetic_to_ecef(0.0, 90.0), (0, EARTH_RADIUS, 0), atol=1e-6)
    for lat, lon, h in ((45.0, 10.0, 0.0), (-33.3, -70.5, 4e5), (89.9, 120.0, 3.5e7)):
        back = ecef_to_geodetic(geodetic_to_ecef(lat, lon, h))
        assert back[0] == pytest.approx(lat, abs=1e-9) and back[1] == pytest.approx(lon)
        assert back[2] == pytest.approx(h, abs=1e-4)


def test_the_moon_at_the_2026_eclipses_and_its_light():
    from orbital_worlds.frames import moon_position, moonlight

    # total lunar eclipse, 2026-03-03 11:33 UTC (greatest eclipse): opposite the Sun
    when = datetime(2026, 3, 3, 11, 33, tzinfo=timezone.utc)
    moon, distance = moon_position(when)
    angle = math.degrees(math.acos(float(moon @ -sun_direction(when))))
    assert angle < 1.0 and 356e6 < distance < 407e6
    assert moonlight(when) == pytest.approx(2.5e-6, rel=0.15)
    # total solar eclipse, 2026-08-12 17:46 UTC: in front of the Sun (geocentric, < 1 deg)
    when = datetime(2026, 8, 12, 17, 46, tzinfo=timezone.utc)
    moon, _ = moon_position(when)
    assert math.degrees(math.acos(float(moon @ sun_direction(when)))) < 1.0
    assert moonlight(when) < 1e-9  # new Moon
    eci, _ = moon_position(when, "eci")
    assert np.allclose(eci_to_ecef(when) @ eci, moon, atol=1e-9)


def test_a_stage_camera_projects_its_target_to_the_image_centre(tmp_path):
    # the contract of the engine examples: a camera of the stage (OpenGL convention) placed in
    # ECEF with the run's transform, as examples/compose.py reads it
    import json

    from orbital_worlds.frames import Camera, intrinsics, sun_direction
    from orbital_worlds.stage import RunWriter, StageFrame, look_at_gl

    frame = StageFrame.enu(21.0, -157.5, 420e3)
    target = np.array([1.0, -2.0, 0.5])
    pose = look_at_gl((14.0, -6.0, 9.0), target)
    K = intrinsics(640, 480, 50.0)
    writer = RunWriter(tmp_path, 640, 480, K, frame, engine="test")
    writer.add("f0", "2026-09-22T22:20:00Z", pose, np.zeros((480, 640, 4), np.float32))
    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    cam = Camera.from_usd(run["frames"][0]["world_from_camera"], np.array(run["K"]), 640, 480,
                          np.array(run["world_to_ecef"]))
    p = cam.rotation.T @ (frame.to_ecef(target) - cam.position)  # optical axes: z forward
    u, v = (cam.K @ (p / p[2]))[:2]
    assert p[2] > 0 and abs(u - 320) < 1e-6 and abs(v - 240) < 1e-6
    # a point above the target (+Z, up) shows above the centre (smaller v)
    q = cam.rotation.T @ (frame.to_ecef(target + [0, 0, 1.0]) - cam.position)
    assert (cam.K @ (q / q[2]))[1] < 240
    # the Sun and the Earth in the stage; the orbital frame
    when = datetime(2026, 9, 22, 22, 20, tzinfo=timezone.utc)
    assert np.allclose(frame.axes @ frame.sun(when), sun_direction(when))
    assert frame.nadir()[2] < -0.999
    lvlh = StageFrame.lvlh(frame.origin, frame.axes @ [7600.0, 0.0, 0.0])
    assert np.allclose(lvlh.axes.T @ lvlh.axes, np.eye(3), atol=1e-12)
    assert np.allclose(lvlh.axes[:, 2], frame.origin / np.linalg.norm(frame.origin))


@pytest.mark.parametrize("spherical", [False, True])
@pytest.mark.parametrize("lat, lon", [(15.0, -150.0), (0.0, 0.0), (-60.0, 75.0), (90.0, 0.0)])
def test_a_camera_looking_straight_down_has_the_north_up(lat, lon, spherical):
    camera = Camera.over(lat, lon, 20000e3, lat, lon, 64, 64, 30.0, spherical=spherical)
    r = camera.rotation
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
    assert np.linalg.det(r) > 0
    down = -camera.position / np.linalg.norm(camera.position)
    assert r[:, 2] @ down > 0.999
    np.testing.assert_allclose(-r[:, 1], enu_axes(lat, lon)[:, 1], atol=1e-9)  # image up: north


def test_look_at_along_the_vertical_takes_the_earths_axis_for_up():
    r = look_at((7e6, 0, 0), (6e6, 0, 0))
    np.testing.assert_allclose(-r[:, 1], [0, 0, 1], atol=1e-12)
    r = look_at((0, 0, 7e6), (0, 0, 6e6))  # over the pole
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)


def test_the_earth_sun_distance_over_2026():
    # the orbit's eccentricity 0.0167: nearest in the first days of January, farthest in the
    # first days of July, 1 AU on average
    from datetime import timedelta

    from orbital_worlds.frames import sun_distance, sun_irradiance

    days = [datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=6 * i)
            for i in range(4 * 365)]  # fmt: skip
    r = np.array([sun_distance(d) for d in days])
    near, far = days[int(r.argmin())], days[int(r.argmax())]
    assert near.month == 1 and near.day <= 6 and r.min() == pytest.approx(0.9833, abs=3e-4)
    assert far.month == 7 and far.day <= 8 and r.max() == pytest.approx(1.0167, abs=3e-4)
    assert r.mean() == pytest.approx(1.0001, abs=2e-4)
    assert sun_irradiance(days[0]) == pytest.approx(1 / sun_distance(days[0]) ** 2)
