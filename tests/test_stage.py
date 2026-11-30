import json
from datetime import timedelta

import numpy as np
import pytest

from orbital_earth.frames import as_utc
from orbital_earth.stage import (
    EnvironmentSeries,
    StageFrame,
    environment_offset,
    read_hdr,
    write_environment_plan,
)


def _moving_frame(start):
    """A stage riding 7.6 km/s along the equator (a crude orbit, enough for the plan)."""

    def frame_at(when):
        s = (as_utc(when) - start).total_seconds()
        angle = 7600.0 * s / 6.8e6
        p = 6.8e6 * np.array([np.cos(angle), np.sin(angle), 0.0])
        v = np.array([-np.sin(angle), np.cos(angle), 0.0])
        return StageFrame.lvlh(p, v)

    return frame_at


def _fake_maps(folder, plan):
    """Stand-in for `orbital-earth environments`: empty maps with their JSON."""
    for m in plan["maps"]:
        (folder / f"{m['name']}.hdr").write_bytes(b"")
        meta = {"k_rgb": [1.0, 1.0, 1.0], "utc": m["utc"], "position_ecef": m["position_ecef"]}
        (folder / f"{m['name']}.json").write_text(json.dumps(meta), encoding="utf-8")


def test_a_plan_follows_the_stage_and_the_series_blends_the_maps_in_time(tmp_path):
    start = as_utc("2026-09-22T22:20:00Z")
    frame_at = _moving_frame(start)
    path = write_environment_plan(tmp_path, start, start + timedelta(seconds=2.5), frame_at,
                                  step_s=1.0, width=64)  # fmt: skip
    plan = json.loads(path.read_text(encoding="utf-8"))
    assert [m["utc"][17:] for m in plan["maps"]] == ["00Z", "01Z", "02Z", "02.500000Z"]
    for m in plan["maps"]:  # each map at the stage's place and in its axes then
        f = frame_at(m["utc"])
        assert np.allclose(m["position_ecef"], f.origin) and np.allclose(m["axes"], f.axes)

    with pytest.raises(FileNotFoundError):
        EnvironmentSeries(tmp_path)  # the maps not made yet
    _fake_maps(tmp_path, plan)
    series = EnvironmentSeries(tmp_path)
    names = lambda blend: [(p.stem, round(w, 6)) for p, w in blend]  # noqa: E731
    assert names(series.at(start)) == [("env00000", 1.0)]
    assert names(series.at(start + timedelta(seconds=1.25))) == [("env00001", 0.75),
                                                                ("env00002", 0.25)]
    assert names(series.at(start + timedelta(seconds=2.0))) == [("env00002", 1.0),
                                                               ("env00003", 0.0)]
    assert names(series.at(start + timedelta(seconds=9))) == [("env00003", 1.0)]
    assert names(series.at(start - timedelta(seconds=9))) == [("env00000", 1.0)]

    # the offset to a map: the stage travelled 7.6 km in a second
    km, s = environment_offset(series.path("env00000"), frame_at(start + timedelta(seconds=1)
                                                                 ).origin, start)
    assert km == pytest.approx(7.6, rel=1e-3) and s == 0


def test_the_hdr_reader_reads_what_opencv_writes(tmp_path):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    image = (rng.random((16, 32, 3)) * np.logspace(-8, 1, 32)[None, :, None]).astype(np.float32)
    cv2.imwrite(str(tmp_path / "map.hdr"), image[..., ::-1].copy())
    back = read_hdr(tmp_path / "map.hdr")
    assert back.shape == image.shape
    decoded = cv2.imread(str(tmp_path / "map.hdr"), cv2.IMREAD_UNCHANGED)[..., ::-1]
    assert np.array_equal(back, decoded)  # the same decoding as OpenCV
    # RGBE: an 8-bit mantissa per channel on the pixel's shared exponent
    assert (np.abs(back - image) <= image.max(axis=2, keepdims=True) / 64).all()


def test_the_circular_orbit_keeps_its_radius_and_closes_after_a_period():
    from orbital_earth.constants import GM
    from orbital_earth.frames import eci_to_ecef, geodetic_to_ecef
    from orbital_earth.stage import circular_orbit

    start = as_utc("2026-09-22T22:20:00Z")
    orbit = circular_orbit(start, 21.0, -157.5, 420e3, 51.6)
    p0, v0 = orbit(0.0)
    assert np.allclose(p0, geodetic_to_ecef(21.0, -157.5, 420e3), atol=1e-6)
    r = np.linalg.norm(p0)
    period = 2 * np.pi * np.sqrt(r**3 / GM)
    for t in (0.0, 600.0, 2000.0):
        p, v = orbit(t)
        assert np.linalg.norm(p) == pytest.approx(r, rel=1e-12)
        assert np.linalg.norm(v) == pytest.approx(np.sqrt(GM / r), rel=1e-12)
        assert abs(p @ v) < 1e-6 * r * np.linalg.norm(v)  # circular: velocity across the radius
    # after a period the same inertial point (the Earth has turned under it)
    to_eci = lambda t: eci_to_ecef(start + timedelta(seconds=t)).T  # noqa: E731
    assert np.allclose(to_eci(period) @ orbit(period)[0], to_eci(0) @ p0, atol=1e-3)
    assert np.degrees(np.arccos(abs(np.cross(to_eci(0) @ p0, to_eci(0) @ v0)[2])
                                / np.linalg.norm(np.cross(p0, v0)))) == pytest.approx(
        51.6, abs=0.05)  # about the inertial frame's pole (precession and nutation: ~0.01 deg)
