import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from orbital_worlds.data import clear
from orbital_worlds.data.cloudprops import colormap, decode
from orbital_worlds.data.gibs import estimate, tiles, true_colour
from orbital_worlds.data.layout import Inputs, month_span
from orbital_worlds.data.patch import (
    STRETCH_IN,
    STRETCH_OUT,
    assemble,
    clear_mapping,
    reflectance,
    srgb_decode,
    terrain_patch,
    water_fraction,
    water_mask,
)
from orbital_worlds.data.scene import clamp_box, tile_grid, tile_px, visible_region
from orbital_worlds.frames import Camera

NOAA21 = ["1 54234U 22150A   26321.26777003  .00000068  00000+0  52906-4 0  9993",
          "2 54234  98.7210 257.5605 0002730 105.0819 255.0659 14.19559540208266"]


def test_clear_mapping_recovers_the_surface_under_clouds_without_plateaus():
    # VIIRS clear reflectance = 0.4 x the Blue Marble's linear value + 0.01, with 40 % of the
    # pixels under clouds that only brighten them, more often on the darker codes
    rng = np.random.default_rng(0)
    codes = rng.integers(10, 240, size=(400, 400, 3)).astype(np.uint8)
    truth = 0.4 * srgb_decode(codes / 255.0) + 0.01
    total = truth + rng.normal(0, 0.003, truth.shape).astype(np.float32)
    cloudy = rng.random((400, 400)) < np.where(codes[..., 1] < 100, 0.6, 0.2)
    total[cloudy] += rng.uniform(0.2, 0.6, (int(cloudy.sum()), 1)).astype(np.float32)
    table, fits = clear_mapping(codes, total, np.ones((400, 400), bool))
    v = np.arange(10, 240)
    expected = 0.4 * srgb_decode(v / 255.0) + 0.01
    assert np.allclose(table[v, 1], expected, atol=0.006)
    assert abs(fits[0][0] - 0.4) < 0.02


def test_water_mask_takes_navy_and_dark_coastal_water_and_leaves_desert_and_cloud():
    colours = [(10, 20, 50), (40, 80, 120), (0, 2, 9), (190, 150, 110), (230, 230, 230)]
    image = np.concatenate([np.full((8, 8, 3), c, np.uint8) for c in colours], axis=1)
    mask = water_mask(image)
    assert [bool(mask[4, 8 * i + 4]) for i in range(5)] == [True, True, True, False, False]


def test_the_water_fraction_is_the_share_of_the_texel_area_on_the_coast(tmp_path):
    # a Blue Marble tile (512 px) with the coast at x = 200 (sea west, desert east) and a
    # round lake; at 96 px a tile (the global layer's texel, 16/3 source pixels each) the
    # coast's texel 37 (source 197.3 to 202.7) is half water, the open sea all water, the
    # desert none; the lake's area is kept (the mean of the fraction is the mean of the mask)
    tile = np.empty((512, 512, 3), np.uint8)
    tile[:, :200] = (10, 20, 60)
    tile[:, 200:] = (190, 150, 110)
    yy, xx = np.mgrid[:512, :512]
    lake = (yy - 300) ** 2 + (xx - 380) ** 2 < 40**2
    tile[lake] = (10, 20, 60)
    cv2.imwrite(str(tmp_path / "3_7.jpg"), tile[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 100])
    frac = water_fraction(tmp_path, [3], [7], 96)
    assert frac.shape == (96, 96)
    assert np.all(frac[:, :36] > 0.99) and np.all(frac[:150 * 96 // 512, 40:] < 0.01)
    assert np.allclose(frac[:40, 37], 0.5, atol=0.07)
    mask = water_mask(tile)
    assert abs(float(frac.mean()) - float(mask.mean())) < 2e-3
    assert water_fraction(tmp_path, [3], [8], 96).max() == 0.0  # a missing tile: no water


def test_terrain_patch_samples_the_global_grid_on_the_patch_grid(tmp_path):
    # a 1-degree global grid whose value is the column index: a patch at 0.25 degrees reads
    # the longitude of each pixel centre (minus half a cell), sea (negative) clipped to zero
    grid = np.tile(np.arange(360, dtype=np.int16), (180, 1))
    grid[100:] = -50
    np.save(tmp_path / "g.npy", grid)
    out = terrain_patch(tmp_path / "g.npy", 30.0, 10.0, 8, 8, 0.25)
    lon_centres = 10.0 + (np.arange(8) + 0.5) * 0.25 + 180.0 - 0.5
    assert np.allclose(out[0], lon_centres, atol=1e-3)
    assert np.all(terrain_patch(tmp_path / "g.npy", -20.0, 10.0, 4, 4, 0.25) == 0)


def test_assemble_puts_each_tile_at_the_tile_size(tmp_path):
    for col, colour in ((0, (200, 30, 30)), (1, (30, 30, 200))):
        cv2.imwrite(str(tmp_path / f"3_{col}.jpg"), np.full((512, 512, 3), colour, np.uint8))
    image = assemble(tmp_path, [3], [0, 1], size=128)
    assert image.shape == (128, 256, 3)
    assert np.allclose(image[:, :128].reshape(-1, 3).mean(0), (30, 30, 200), atol=3)  # BGR file
    assert np.allclose(image[:, 128:].reshape(-1, 3).mean(0), (200, 30, 30), atol=3)


@pytest.mark.parametrize(
    "box",
    [(0.24, 40.7, 176.2, 214.57), (-10.0, 5.0, -20.0, 30.0), (-90.0, 90.0, -180.0, 179.999),
     (60.0, 90.0, 170.0, 190.0)],
)  # fmt: skip
def test_tile_grid_counts_the_tiles_that_gibs_snapping_takes(box):
    level_span = 288.0 / 2**7
    todo, span = tiles(list(box), 7)
    rows, cols = tile_grid(list(box), level_span)
    assert span == level_span
    assert rows == len({r for r, _ in todo})
    assert cols == len({c for _, c in todo})


def test_tile_px_keeps_full_resolution_when_it_fits_and_coarsens_a_whole_disc():
    span = 288.0 / 2**7
    region = tile_grid([0.24, 40.7, 176.2, 214.57], span)
    assert region == (19, 18) and tile_px(*region, max_mpx=90.0) == 512
    disc = tile_grid(clamp_box([-81.0, 81.0, -81.0, 81.0]), span)  # GEO: the whole disc
    px = tile_px(*disc, max_mpx=90.0)
    assert disc[0] * disc[1] * px * px <= 90e6
    assert 1.5 < span / px * 111.2 < 2.5  # ~2 km texels
    assert clamp_box([-95.0, 95.0, -200.0, 200.0]) == [-90.0, 90.0, -180.0, 179.999]


def test_a_coarser_tile_keeps_the_mean_light_not_the_mean_code(tmp_path):
    # half cloud (reflectance 0.8) and half ocean (0.03): the texel is 0.415, not the 0.19 of
    # the area mean of the stretched codes
    codes = np.interp([0.8 / 1.1 * 255, 0.03 / 1.1 * 255], STRETCH_IN, STRETCH_OUT)
    tile = np.zeros((512, 512, 3), np.uint8)
    tile[:, :256], tile[:, 256:] = round(codes[0]), round(codes[1])
    cv2.imwrite(str(tmp_path / "0_0.png"), tile)
    (tmp_path / "0_0.png").rename(tmp_path / "0_0.jpg")  # lossless stand-in for the JPEG
    small = assemble(tmp_path, [0], [0], size=64)
    assert abs(float(reflectance(small)[:, 28:36].mean()) - 0.415) < 0.01
    assert abs(float(reflectance(small).mean()) - 0.415) < 0.01


def test_the_global_box_is_the_whole_gibs_grid():
    todo, span = tiles([-90.0, 90.0, -180.0, 179.999], 7)
    assert len(todo) == 160 * 80 and span == 2.25
    assert estimate([-90.0, 90.0, -180.0, 179.999])[1] == pytest.approx(460.8)


def test_visible_region_of_a_nadir_camera_contains_its_nadir():
    cam = Camera.over(45.0, 170.0, 500e3, 45.0001, 170.0, 64, 48, 40.0)
    region = visible_region([(cam, "2026-09-22T12:00:00Z")], step_px=8, margin_deg=0.5)
    b = region["box_deg"]
    assert b["lat_min"] < 45.0 < b["lat_max"] and b["lon_min"] < 170.0 < b["lon_max"]
    # ~364 km across at 500 km with a 40 deg field: a few degrees
    assert 2.0 < b["lat_max"] - b["lat_min"] < 6.0
    away = Camera.looking_at(cam.position, cam.position * 2, 64, 48, 40.0, up=(0, 0, 1))
    assert visible_region([(away, "2026-09-22T12:00:00Z")]) is None


def test_visible_region_across_the_antimeridian_stays_one_box():
    cam = Camera.over(0.0, 179.9, 800e3, 0.0001, 179.9, 64, 48, 60.0)
    b = visible_region([(cam, "2026-09-22T12:00:00Z")], margin_deg=0.0)["box_deg"]
    assert 170.0 < b["lon_min"] < 179.9 < b["lon_max"] < 190.0


def test_colormap_and_decode_of_a_retrieval_tile(tmp_path):
    xml = tmp_path / "cm.xml"
    xml.write_text('<ColorMap><ColorMapEntry rgb="10,20,30" value="[0,2)"/>'
                   '<ColorMapEntry rgb="200,0,0" value="[2,4)"/>'
                   '<ColorMapEntry rgb="0,0,0" value="nd" nodata="true"/></ColorMap>')
    assert colormap(xml) == {(10, 20, 30): 1.0, (200, 0, 0): 3.0}
    # level 6 of the 1km set: 4.5 deg per tile; one tile at row 0, column 40 (0-4.5 E)
    rgba = np.zeros((512, 512, 4), np.uint8)
    rgba[:256] = (10, 20, 30, 255)
    rgba[256:, :100] = (200, 0, 0, 255)
    Image.fromarray(rgba).save(tmp_path / "0_40.png")
    grid, meta = decode(tmp_path, xml, [86.0, 89.0, 0.5, 4.0])
    assert meta == {"lat_max": 90.0, "lon_min": 0.0, "deg_per_px": 4.5 / 512}
    assert grid[0, 0] == 1.0 and grid[300, 10] == 3.0 and np.isnan(grid[300, 300])


def test_clear_composite_takes_the_low_quantile_day(tmp_path):
    days = []
    for i, level in enumerate((200, 60, 70, 255)):  # one cloudy, two clear, one saturated
        d = tmp_path / f"day{i}"
        d.mkdir()
        cv2.imwrite(str(d / "1_1.png"), np.full((8, 8, 3), level, np.uint8))
        (d / "1_1.png").rename(d / "1_1.jpg")
        days.append(d)
    colour, count = clear.composite([d / "1_1.jpg" for d in days], 0.25)
    assert count.max() == 4 and colour[0, 0, 0] == 70  # round(0.25 x 3) = 1: the second darkest


def test_layout_paths_and_month_span(tmp_path):
    assert month_span("2026-02-14") == ("2026-02-01", "2026-02-28")
    inputs = Inputs(tmp_path, "2026-09-22")
    assert inputs.tiles() == tmp_path / "gibs" / true_colour("NOAA21") / "2026-09-22" / "7"
    assert inputs.blue_marble is None and inputs.cloud_props is None
    assert inputs.merge() == (None, [], [])


def test_seams_lie_between_passes():
    pytest.importorskip("sgp4")
    pytest.importorskip("scipy")
    from orbital_worlds.data.seams import drawn_pass, passes, seam_distance

    tracks = passes(NOAA21, datetime(2026, 9, 22), step_s=10.0)
    assert 14 <= len(tracks) <= 18  # ~14.2 orbits a day, those across the date line split
    lat = np.full((1, 360), 0.0)
    lon = np.arange(-180.0, 180.0)[None, :]
    label, when = drawn_pass(lat, lon, tracks)
    assert (label >= 0).mean() > 0.9  # the equator is seen nearly everywhere in a day
    dist = seam_distance(label, 1.0)
    assert dist.max() > 300  # far from a seam in the middle of a swath


@pytest.mark.data
@pytest.mark.skipif(not os.environ.get("ORBITAL_WORLDS_DATA"), reason="ORBITAL_WORLDS_DATA unset")
def test_a_small_patch_from_the_downloaded_data(tmp_path):
    from orbital_worlds.data.patch import build_patch

    inputs = Inputs(os.environ["ORBITAL_WORLDS_DATA"], os.environ.get("ORBITAL_WORLDS_DATE",
                                                                     "2026-09-22"))
    meta = build_patch(inputs.tiles(), [20.0, 24.0, -158.0, -153.0], tmp_path,
                       inputs.blue_marble, clear_composite=inputs.clear, terrain=inputs.terrain,
                       cloud_props=inputs.cloud_props, cloud_props_date=inputs.day,
                       day=inputs.day)
    assert meta["shape"] == [1536, 2048]  # snapped to 3 x 4 tiles of 512 px
    for name in ("own.png", "surface.png", "terrain.npy", "cot.npy", "patch.json"):
        assert (Path(tmp_path) / name).exists()
    json.loads((Path(tmp_path) / "patch.json").read_text())


def test_permanent_ice_is_surface_not_cloud(tmp_path):
    # one polar tile (level 7, row 4: 81-78.75 N): ice in the western quarter (Blue Marble
    # white, the day at reflectance 0.9), desert in the middle half (the day = the planet's
    # land mapping of the Blue Marble), clear sea in the eastern quarter. The land mapping is
    # the planet's, given (fits=), as the global layer gives it to the tiled product's blocks:
    # fitted on this tile alone (two exact points, desert and ice) the trimmed fit's choice is
    # left to rounding
    from orbital_worlds.data.patch import build_patch

    day, bm = tmp_path / "day" / "2026-09-22" / "7", tmp_path / "bm"
    day.mkdir(parents=True)
    bm.mkdir()

    def coded(reflectance):
        return np.interp(np.asarray(reflectance) / 1.1 * 255, STRETCH_IN, STRETCH_OUT).round()

    gain, offset = np.array([0.595, 0.579, 0.584]), np.array([0.056, 0.065, 0.071])
    desert_bm = np.array([180, 140, 100])
    desert_day = coded(gain * srgb_decode(desert_bm / 255.0) + offset)
    tile = np.empty((512, 512, 3), np.uint8)  # RGB
    tile[:, :128], tile[:, 128:384], tile[:, 384:] = coded(0.9), desert_day, coded(0.05)
    clear = np.empty((512, 512, 3), np.uint8)
    clear[:, :128], clear[:, 128:384], clear[:, 384:] = 245, desert_bm, (10, 20, 50)
    for folder, image in ((day, tile), (bm, clear)):
        cv2.imwrite(str(folder / "4_84.png"), image[..., ::-1])
        (folder / "4_84.png").rename(folder / "4_84.jpg")
    box = [79.0, 80.5, 10.0, 11.0]
    build_patch(day, box, tmp_path / "fit", bm, tile_px=64)
    fixed = dict(np.load(tmp_path / "fit" / "fits.npz"))
    lin = srgb_decode(np.arange(256) / 255.0)[:, None]
    fixed["mapping"] = np.clip(gain * lin + offset, 0, 1).astype(np.float32)
    fixed["land_fit"] = np.stack([gain, offset], 1)
    np.savez(tmp_path / "fits.npz", **fixed)
    for ice in (True, False):
        out = tmp_path / f"patch-{ice}"
        meta = build_patch(day, box, out, bm, tile_px=64, ice=ice, fits=tmp_path / "fits.npz")
        own = srgb_decode(cv2.imread(str(out / "own.png"))[..., ::-1] / 255.0) @ [0.2126, 0.7152,
                                                                                 0.0722]
        surface = srgb_decode(cv2.imread(str(out / "surface.png"))[..., ::-1] / 255.0)
        if ice:
            assert meta["ice_fraction"] == pytest.approx(0.25, abs=0.05)
            assert own[:, 2:14].max() < 0.01  # no cloud on the ice
            assert surface[:, 2:14].mean() > 0.8  # the ice as bright as the day shows it
        else:
            assert own[:, 2:14].mean() > 0.2  # the former behaviour: ice taken for cloud
        assert own[:, 20:44].max() < 0.05  # desert and sea clear, either way
        assert own[:, 52:62].max() < 0.05


def test_late_snow_the_composite_sees_dark_keeps_its_clouds_and_no_data_leaves_the_fit(tmp_path):
    # one polar tile in four quarters (west to east): ice (Blue Marble white, the month's
    # composite white, a cloud of 0.9 on the day); a patch of late snow in the Blue Marble that
    # the composite sees dark, under the same cloud; desert of graded colour, clear; and white
    # Blue Marble the day did not see (no data, black) nor the composite, then sea
    from orbital_worlds.data.patch import build_patch

    day, bm, comp = (tmp_path / "day" / "2026-09-22" / "7", tmp_path / "bm", tmp_path / "comp")
    for folder in (day, bm, comp):
        folder.mkdir(parents=True)

    def coded(reflectance):
        return np.interp(np.asarray(reflectance) / 1.1 * 255, STRETCH_IN, STRETCH_OUT).round()

    gain, offset = np.array([0.595, 0.579, 0.584]), np.array([0.056, 0.065, 0.071])
    grade = np.linspace(0.0, 1.0, 512)[:, None, None]
    desert_bm = (np.array([120, 90, 60]) + grade * np.array([100, 90, 80])).round()  # (512, 1, 3)
    desert_day = coded(gain * srgb_decode(desert_bm / 255.0) + offset)
    tile = np.zeros((512, 512, 3), np.uint8)
    clear = np.full((512, 512, 3), 245, np.uint8)
    composite = np.zeros((512, 512, 3), np.uint8)
    days = np.zeros((512, 512), np.uint8)
    tile[:, :256] = coded(0.9)
    tile[:, 256:384] = desert_day
    clear[:, 256:384] = desert_bm
    composite[:, :128], composite[:, 128:256], composite[:, 256:384] = (coded(0.8), coded(0.1),
                                                                        desert_day)  # fmt: skip
    days[:, :384] = 10
    tile[:, 448:], clear[:, 448:] = coded(0.05), (10, 20, 50)  # and a strip of clear sea
    for folder, image in ((day, tile), (bm, clear), (comp, composite)):
        cv2.imwrite(str(folder / "4_84.png"), image[..., ::-1])
        (folder / "4_84.png").rename(folder / "4_84.jpg")
    cv2.imwrite(str(comp / "4_84.days.png"), days)
    out = tmp_path / "patch"
    meta = build_patch(day, [79.0, 80.5, 10.0, 11.0], out, bm, clear_composite=comp, tile_px=64)
    own = srgb_decode(cv2.imread(str(out / "own.png"))[..., ::-1] / 255.0) @ [0.2126, 0.7152,
                                                                             0.0722]
    assert own[:, 2:14].max() < 0.01  # ice: no cloud of its own
    assert own[:, 18:30].mean() > 0.3  # late snow the composite saw dark: its cloud kept
    assert own[:, 36:44].max() < 0.05  # desert clear
    assert meta["ice_fraction"] == pytest.approx(0.25 + 0.125, abs=0.05)  # ice and no data
    # without the ice rule: the land's mapping fitted on what the day saw (desert and the
    # cloud-covered white), never on the black of no data, which pulled the gain below zero
    clear[:, :256] = desert_bm[::-1]  # the white quarters as desert the day saw
    tile[:, :256] = desert_day[::-1]
    for folder, image in ((day, tile), (bm, clear)):
        cv2.imwrite(str(folder / "4_84.png"), image[..., ::-1])
        (folder / "4_84.png").replace(folder / "4_84.jpg")
    meta = build_patch(day, [79.0, 80.5, 10.0, 11.0], tmp_path / "fit", bm, tile_px=64,
                       ice=False)  # fmt: skip
    fits = np.array(meta["land_fit_gain_offset"])
    assert np.allclose(fits[:, 0], gain, atol=0.05) and np.allclose(fits[:, 1], offset, atol=0.03)


def test_blend_fills_the_gaps_of_the_main_mosaic_and_keeps_it_elsewhere():
    from orbital_worlds.data.patch import blend

    total = np.full((60, 60, 3), 0.2, np.float32)
    total[:, 20:30] = 0.0  # a gap between swaths
    other = np.full((60, 60, 3), 0.5, np.float32)
    keep = np.ones((60, 60), np.float32)  # far from any seam of the main mosaic
    merged, share = blend(total, keep, [(other, np.ones((60, 60), np.float32))])
    assert np.allclose(merged[:, 24], 0.5, atol=1e-3)  # the gap filled by the other satellite
    assert np.allclose(merged[:, 5], 0.2) and np.allclose(merged[:, 50], 0.2)  # main kept
    assert 0.1 < share < 0.4
    # nothing to fill with: the main mosaic as it was
    merged, _ = blend(total, keep, [(np.zeros_like(other), np.ones((60, 60), np.float32))])
    assert np.allclose(merged, total)


def test_mask_of_a_single_colour_layer(tmp_path):
    from orbital_worlds.data.cloudprops import mask

    rgba = np.zeros((512, 512, 4), np.uint8)
    rgba[:100, :50] = (255, 100, 100, 255)  # sea ice in the tile's north-west corner
    Image.fromarray(rgba).save(tmp_path / "0_0.png")
    grid, meta = mask(tmp_path, [80.0, 89.0, -179.0, -170.0], 4)  # level 4: 18 deg tiles
    assert meta["deg_per_px"] == 18.0 / 512 and meta["lat_max"] == 90.0
    assert grid[:100, :50].all() and not grid[200:].any()


def test_the_lights_calibration_recovers_a_known_radiance_law(tmp_path):
    # a Black Marble tile of known values v and a day/night band tile of radiance
    # 0.45 + 8 v^0.85 (saturated pixels 12 nW), coded with a colormap of 0.1 nW steps
    from orbital_worlds.data.lights import calibrate, lights_value

    box = [0.5, 8.5, 0.5, 8.5]
    (r, c), = tiles(box, 5)[0]
    rng = np.random.default_rng(0)
    red = rng.integers(0, 256, (512, 512)).astype(np.uint8)
    bm = np.zeros((512, 512, 3), np.uint8)
    bm[..., 0] = red
    v = lights_value(bm)
    radiance = np.where(v >= 0.98, 12.0, 0.45 + 8.0 * np.power(v, 0.85))
    level = np.clip((radiance / 0.1).astype(int), 0, 380)
    rgba = np.zeros((512, 512, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3] = level // 256, level % 256, 7, 255
    entries = "".join(f'<ColorMapEntry rgb="{i // 256},{i % 256},7" transparent="false" '
                      f'value="[{i * 0.1:.1f},{(i + 1) * 0.1:.1f})"/>' for i in range(381))
    (tmp_path / "cmap.xml").write_text(f"<ColorMaps><ColorMap>{entries}</ColorMap></ColorMaps>")
    (tmp_path / "bm").mkdir()
    (tmp_path / "dnb").mkdir()
    cv2.imwrite(str(tmp_path / "bm" / f"{r}_{c}.png"), bm[..., ::-1])
    Image.fromarray(rgba).save(tmp_path / "dnb" / f"{r}_{c}.png")
    fit = calibrate(tmp_path / "bm", tmp_path / "dnb", tmp_path / "cmap.xml", [box])
    assert fit["exponent"] == pytest.approx(0.85, abs=0.05)
    assert fit["gain"] == pytest.approx(8.0, rel=0.1)
    assert fit["saturated"]["median"] == pytest.approx(12.0, abs=0.2)


def test_day_seam_puts_the_jump_of_a_day_on_the_night_side():
    from datetime import datetime, timezone

    from orbital_worlds.data.seams import day_seam

    utc = timezone.utc
    # 22:20 UTC on the 22nd: the passes east of 47.5 E from the 23rd; there it is 1:30 local
    other, lon, side = day_seam("2026-09-22", datetime(2026, 9, 22, 22, 20, tzinfo=utc))
    assert (other, side) == ("2026-09-23", "east") and lon == pytest.approx(47.5)
    assert (22 + 20 / 60 + lon / 15) % 24 == pytest.approx(1.5)
    # 03:00 UTC: the passes west of 22.5 W from the 21st
    other, lon, side = day_seam("2026-09-22", datetime(2026, 9, 22, 3, 0, tzinfo=utc))
    assert (other, side) == ("2026-09-21", "west") and lon == pytest.approx(-22.5)
    # 13:30 UTC: the antimeridian is already at 1:30 local
    assert day_seam("2026-09-22", datetime(2026, 9, 22, 13, 30, tzinfo=utc)) is None
    with pytest.raises(ValueError):
        day_seam("2026-09-22", datetime(2026, 9, 24, 12, 0, tzinfo=utc))


def test_a_strip_of_another_day_takes_the_columns_on_its_side(tmp_path):
    from orbital_worlds.data.patch import assemble, strip_columns

    day, other = tmp_path / "day", tmp_path / "other"
    for folder, value in ((day, 60), (other, 200)):
        folder.mkdir()
        for c in (10, 11, 12, 13):
            cv2.imwrite(str(folder / f"0_{c}.png"), np.full((8, 8, 3), value, np.uint8))
            (folder / f"0_{c}.png").rename(folder / f"0_{c}.jpg")
    span = 2.25
    seam = -180 + 12 * span + 0.4  # nearest tile edge: column 12
    assert strip_columns((other, seam, "east"), 10, 4, span).tolist() == [False, False, True, True]
    assert strip_columns((other, seam, "west"), 10, 4, span).tolist() == [True, True, False, False]
    image = assemble(day, [0], [10, 11, 12, 13], 8, (other, seam, "east"), 10, span)
    assert image[:, :16].max() < 100 and image[:, 16:].min() > 150


def _osisaf_file(path, hemisphere, conc):
    """A file laid out as an OSI SAF sea-ice concentration (25 km cells for the test)."""
    import h5py

    north = hemisphere == "nh"
    n = conc.shape[0]
    xc = (np.arange(n) - (n - 1) / 2) * 25.0
    with h5py.File(path, "w") as f:
        g = f.create_dataset("Polar_Stereographic_Grid", data=np.int32(0))
        g.attrs["semi_major_axis"] = np.array([6378273.0])
        g.attrs["semi_minor_axis"] = np.array([6356889.44891])
        g.attrs["latitude_of_projection_origin"] = np.array([90.0 if north else -90.0])
        g.attrs["standard_parallel"] = np.array([70.0 if north else -70.0])
        g.attrs["straight_vertical_longitude_from_pole"] = np.array([-45.0 if north else 0.0])
        f.create_dataset("xc", data=xc)
        f.create_dataset("yc", data=xc[::-1].copy())
        f.create_dataset("ice_conc", data=(conc[None] * 100 / 0.01).astype(np.int16))


def test_the_polar_stereographic_puts_the_pole_at_the_origin_and_keeps_true_scale_at_70():
    import math

    from orbital_worlds.data.seaice import polar_stereographic

    grid = {"a": 6378273.0, "b": 6356889.44891, "lat_0": 90.0, "lat_ts": 70.0, "lon_0": -45.0}
    x, y = polar_stereographic(np.array([90.0]), np.array([10.0]), grid)
    assert abs(x[0]) < 1e-6 and abs(y[0]) < 1e-6
    # along the central meridian, y falls; a degree of latitude at 70 N is the ellipsoid's
    # meridian arc there (the scale is true at the standard parallel)
    _, y1 = polar_stereographic(np.array([69.995]), np.array([-45.0]), grid)
    _, y2 = polar_stereographic(np.array([70.005]), np.array([-45.0]), grid)
    a, e2 = 6378273.0, 1 - (6356889.44891 / 6378273.0) ** 2
    phi = math.radians(70.0)
    meridian = a * (1 - e2) / (1 - e2 * math.sin(phi) ** 2) ** 1.5 * math.radians(0.01)
    assert float(y2[0] - y1[0]) == pytest.approx(meridian, rel=1e-4)
    # the south pole by symmetry
    south = dict(grid, lat_0=-90.0, lat_ts=-70.0, lon_0=0.0)
    xs, ys = polar_stereographic(np.array([-75.0]), np.array([90.0]), south)
    xn, yn = polar_stereographic(np.array([75.0]), np.array([-90.0]), dict(grid, lon_0=0.0))
    assert float(xs[0]) == pytest.approx(-float(xn[0]))
    assert float(ys[0]) == pytest.approx(-float(yn[0]))


def test_the_concentration_grid_reads_each_hemisphere_where_it_is(tmp_path):
    # ice (0.8) within 1000 km of the north pole, none elsewhere; the south file all 0.4
    from orbital_worlds.data.seaice import concentration_grid

    n = 161
    xc = (np.arange(n) - 80) * 25e3
    rho = np.hypot(xc[None, :], xc[::-1, None])
    _osisaf_file(tmp_path / "n.nc", "nh", np.where(rho < 1000e3, 0.8, 0.0))
    _osisaf_file(tmp_path / "s.nc", "sh", np.full((n, n), 0.4))
    deg = 1.0
    grid = concentration_grid([tmp_path / "n.nc", tmp_path / "s.nc"], 90.0, -180.0, 180, 360,
                              deg)  # fmt: skip
    lat = 90 - (np.arange(180) + 0.5) * deg
    assert np.allclose(grid[lat > 83], 0.8, atol=0.02)  # < ~800 km from the pole
    assert grid[(lat < 78) & (lat > 40)].max() < 0.01  # beyond ~1300 km: none
    assert np.allclose(grid[(lat < -75) & (lat > -85)], 0.4, atol=0.02)  # within 2000 km
    assert grid[np.abs(lat) < 25].max() == 0.0  # no hemisphere there
    grown = concentration_grid([tmp_path / "n.nc"], 90.0, -180.0, 180, 360, deg, grow_km=500.0)
    assert np.allclose(grown[lat > 78], 0.8, atol=0.02)  # 500 km further
    assert grown[(lat < 74) & (lat > 40)].max() < 0.01


def test_sea_ice_modis_sees_far_from_the_microwaves_ice_is_cloud(tmp_path):
    # a grey cloud over the sea at 80 N that MODIS takes for ice: without ice in the microwaves'
    # analysis within 100 km it stays cloud, with it it is ice; and it is ice without analysis,
    # or with the other hemisphere's only
    from PIL import Image

    from orbital_worlds.data.gibs import SEA_ICE_LEVEL
    from orbital_worlds.data.patch import build_patch

    square = (slice(100, 400), slice(50, 300))
    day, bm, kw, *_ = _lake_and_reef_tile(tmp_path, -500, True, None, [(*square, 0.4)])
    box = [79.0, 80.5, 9.5, 11.0]
    span = 288.0 / 2**SEA_ICE_LEVEL
    folder = tmp_path / "ice"
    folder.mkdir()
    for c in (int(189.0 / span), int(191.2 / span)):
        Image.fromarray(np.full((512, 512, 4), 255, np.uint8)).save(
            folder / f"{int(10.0 / span)}_{c}.png")  # fmt: skip
    n = 161
    _osisaf_file(tmp_path / "none.nc", "nh", np.zeros((n, n)))
    _osisaf_file(tmp_path / "all.nc", "nh", np.full((n, n), 0.9))
    _osisaf_file(tmp_path / "south.nc", "sh", np.zeros((n, n)))
    inside = (slice(140, 340), slice(80, 260))
    for conc, cloud in (("none.nc", True), ("all.nc", False), ("south.nc", False), (None, False)):
        out = tmp_path / f"out-{conc}"
        build_patch(day, box, out, bm, sea_ice_tiles=folder,
                    sea_ice_conc=[tmp_path / conc] if conc else None, **kw)  # fmt: skip
        own, _, fractions = _read(out)
        # (0.4 over the most a hazy ocean gets as background, 0.15)
        assert (own[inside].min() > 0.28) if cloud else (own[inside].max() == 0.0)
        assert np.allclose(fractions[inside][..., 1], 0.0 if cloud else 1.0)


def test_the_passes_are_those_of_the_local_day():
    # GIBS joins its days at the antimeridian: west of ~157 W the afternoon passes of the
    # local day are early on the next UTC day, and the day's first UTC hours there belong to
    # the previous local day
    from orbital_worlds.data.seams import passes

    tracks = passes(NOAA21, datetime(2026, 11, 17), step_s=20.0)
    times = np.concatenate([t for t, _ in tracks])
    units = np.concatenate([u for _, u in tracks])
    lon = np.degrees(np.arctan2(units[:, 1], units[:, 0]))
    local = times / 3600 + lon / 15
    assert ((local >= 0) & (local < 24)).all()
    lat = np.degrees(np.arcsin(units[:, 2]))
    late = (times > 86400) & (np.abs(lat) < 60)  # near the poles a pass sweeps every longitude
    assert late.any() and (lon[late] < -140).all()


def _uniform_winds(path, u=10.0, v=0.0, shear=0.0):
    """A winds-<day>.npz with the wind u + shear x (level index), v everywhere, levels' heights
    1 km apart from 1 km."""
    nt, nl, nlat, nlon = 3, 4, 19, 36
    u_field = u + shear * np.arange(nl, dtype=np.float32)[None, :, None, None]
    z = 1000.0 * (1 + np.arange(nl, dtype=np.float32))[None, :, None, None]
    np.savez(path, u=np.broadcast_to(u_field, (nt, nl, nlat, nlon)).astype(np.float32),
             v=np.full((nt, nl, nlat, nlon), v, np.float32),
             z=np.broadcast_to(z, (nt, nl, nlat, nlon)).astype(np.float32),
             lat=np.linspace(90, -90, nlat).astype(np.float32),
             lon=np.arange(0, 360, 10).astype(np.float32),
             levels=np.array([925, 850, 700, 500], np.float32),
             times=np.array([-43200.0, 0.0, 43200.0]), day="2026-09-22")  # fmt: skip


def test_winds_interpolate_in_height_and_trace_back_along_the_wind(tmp_path):
    from orbital_worlds.data.winds import Winds, steering_height, trace_back

    _uniform_winds(tmp_path / "w.npz", u=10.0, shear=2.0)  # 10, 12, 14, 16 m/s at 1-4 km
    w = Winds(tmp_path / "w.npz")
    u, v = w.at(np.array([0.0, 30.0]), np.array([5.0, 200.0]), np.array([2500.0, 900.0]),
                np.array([0.0, 1000.0]))  # fmt: skip
    assert u == pytest.approx([13.0, 10.0]) and v == pytest.approx([0.0, 0.0])  # held below
    assert steering_height(np.array([3000.0, 1000.0]), np.array([2000.0, 400.0])).tolist() == [
        2600.0, 800.0]
    # 6 h back along 12 m/s (the 2 km level) on the equator: 12 x 21600 m west
    lat, lon = trace_back(w, np.array([0.0]), np.array([10.0]), np.array([0.0]),
                          np.array([-21600.0]), lambda la, lo: np.full(np.shape(la), 2000.0))
    assert float(lat[0]) == pytest.approx(0.0, abs=1e-9)
    assert float(lon[0]) == pytest.approx(10.0 - np.degrees(12 * 21600 / 6.371e6), abs=1e-6)


def test_the_surface_wind_is_fetched_and_mapped(tmp_path):
    from orbital_worlds.data.winds import Winds, _wanted

    idx = "\n".join([
        "1:0:d=2026092212:HGT:500 mb:anl:", "2:100:d=2026092212:UGRD:500 mb:anl:",
        "3:250:d=2026092212:TMP:2 m above ground:anl:",
        "4:300:d=2026092212:UGRD:10 m above ground:anl:",
        "5:420:d=2026092212:VGRD:10 m above ground:anl:", "6:540:d=2026092212:RH:500 mb:anl:",
    ])  # fmt: skip
    assert _wanted(idx) == [(0, 99), (100, 249), (300, 419), (420, 539)]
    _uniform_winds(tmp_path / "w.npz")
    assert Winds(tmp_path / "w.npz").surface_speed(0.0) is None  # winds without it
    data = dict(np.load(tmp_path / "w.npz"))
    shape = (3, 19, 36)
    data["u10"] = np.full(shape, 3.0, np.float32)
    data["v10"] = np.stack([np.full(shape[1:], 4.0), np.full(shape[1:], 0.0),
                            np.full(shape[1:], 0.0)]).astype(np.float32)  # fmt: skip
    np.savez(tmp_path / "s.npz", **data)
    w = Winds(tmp_path / "s.npz")
    speed = w.surface_speed(-21600.0, width=36)  # half way from (3, 4) to (3, 0)
    assert speed.shape == (18, 36)
    assert np.allclose(speed, np.hypot(3.0, 2.0), atol=1e-5)


def test_displacement_takes_each_cloud_back_to_its_own_pass(tmp_path):
    # two passes: the west half seen at 0 h, the east half at +2 h; a uniform 10 m/s eastward
    # wind; to 4 h: the west half traced back 4 h, the east half 2 h; unseen texels stay
    from orbital_worlds.data.advect import displacement
    from orbital_worlds.data.winds import Winds

    _uniform_winds(tmp_path / "w.npz", u=10.0)
    w = Winds(tmp_path / "w.npz")
    lat = np.repeat(np.array([[1.0], [-1.0]]), 4, axis=1)
    lon = np.repeat(np.array([[10.0, 20.0, 30.0, 40.0]]), 2, axis=0)
    t_obs = np.where(lon < 25, 0.0, 7200.0)
    t_obs[1, 3] = np.nan
    top = np.full(lat.shape, 3000.0)
    src_lat, src_lon = displacement(w, lat, lon, top, np.full(lat.shape, 1000.0), t_obs, 14400.0)
    per_h = np.degrees(10 * 3600 / (6.371e6 * np.cos(np.radians(1.0))))
    assert src_lon[0, 0] == pytest.approx(10 - 4 * per_h, abs=1e-3)
    assert src_lon[0, 3] == pytest.approx(40 - 2 * per_h, abs=1e-3)
    assert src_lon[1, 3] == 40.0 and src_lat[1, 3] == -1.0



def test_the_product_moves_each_cloud_for_its_own_time_beside_a_seam(tmp_path, monkeypatch):
    # a box of 40 x 20 deg at 50 N; the west half seen at 19:20, the east half 100 min earlier
    # (the previous orbit's swath); a uniform 10 m/s eastward wind; the product for 19:31. Away
    # from the seam each half moves 10 m/s for its own time: 6.6 km in the west (NW Ontario,
    # 2026-08-05, where the moves smoothed over 600 km gave 21.6 km), 66.6 km in the east. Near
    # the seam the time changes smoothly (no tear: the move is monotonic)
    from orbital_worlds.data import advect

    pytest.importorskip("scipy")

    _uniform_winds(tmp_path / "w.npz", u=10.0)
    box = {"lat_min": 40.0, "lat_max": 60.0, "lon_min": -110.0, "lon_max": -70.0}
    h, w = 200, 400  # 0.1 deg
    np.save(tmp_path / "tops.npy", np.full((h, w), 3000.0, np.float32))
    np.save(tmp_path / "thick.npy", np.full((h, w), 1000.0, np.float32))
    cv2.imwrite(str(tmp_path / "own.png"), np.zeros((h, w, 3), np.uint8))
    (tmp_path / "patch.json").write_text(json.dumps({"box_deg": box}))
    t_west, t_east = 19 * 3600 + 20 * 60.0, 17 * 3600 + 40 * 60.0
    monkeypatch.setattr(advect, "pass_times",
                        lambda tle, day, lat, lon, strip=None: np.where(lon < -90.0, t_west,
                                                                        t_east))  # fmt: skip
    at = datetime.fromisoformat("2026-09-22T19:31:00+00:00")
    advect.advect_product(tmp_path, tmp_path / "w.npz", at, None, "2026-09-22")
    f = np.load(tmp_path / "advection.npz")
    lat, lon = f["lat"], f["lon"]
    i = int(np.argmin(np.abs(lat - 50.0)))
    km = (lon - f["src_lon"][i]) * 111.2 * np.cos(np.radians(50.0))
    west, east = lon < -96.0, lon > -84.0  # 430 km from the seam: ~3 sigma of 150 km
    assert km[west] == pytest.approx(10 * 660 / 1000, rel=0.03)
    assert km[east] == pytest.approx(10 * 6660 / 1000, rel=0.03)
    assert np.all(np.diff(km) >= -0.01)  # from 6.6 to 66.6 km smoothly (float32 noise)

def test_smooth_columns_keep_positive_thicknesses_and_ramp_a_jump_of_the_top():
    from orbital_worlds.data.patch import smooth_columns

    top = np.full((40, 80), 1500.0, np.float32)
    top[:, 40:] = 9000.0  # a jump of the top
    top[:5, :10] = 60.0  # a fog under 100 m
    thick = np.where(top > 5000, 4000.0, 800.0).astype(np.float32)
    thick[:5, :10] = 40.0
    luma = np.full((40, 80), 0.5, np.float32)  # all cloudy
    t, k = smooth_columns(top, thick, luma, deg=0.01, smooth_km=3.0)
    assert (k >= 50).all() and (k <= t - 100 + 1e-3).all()
    step = np.diff(t[20])
    assert step.max() < 0.5 * (9000 - 1500)  # a slope over a few texels, not a wall
    assert t[20, 0] == pytest.approx(1500, rel=0.05) and t[20, -1] == pytest.approx(9000, rel=0.05)


def test_the_composites_white_city_centres_are_saturated_not_dimmer():
    # the Black Marble draws its brightest centres white (255, 255, 255): red less 0.6 x blue
    # alone would read them at 0.85, below the saturated warm white (255, 242, 242)
    from orbital_worlds.data.lights import lights_value, radiance_of

    pixels = np.array([[[255, 242, 242], [255, 255, 255], [120, 90, 80]]], np.uint8)
    v = lights_value(pixels)[0]
    assert v[0] == 1.0 and v[1] == 1.0
    assert radiance_of(v[1]) == radiance_of(v[0]) > radiance_of(v[2])


def test_the_cirrus_halo_decays_with_the_distance_to_the_high_cloud():
    # a high cloud's disc of 10 km at 0 and at 60 N: the halo tau0 exp(-d / L) at d km from
    # its edge, east-west and north-south alike (each band's own scale), 0 far away
    pytest.importorskip("scipy")
    from orbital_worlds.data.patch import veil_halo

    deg = 0.01  # ~1.1 km a pixel north-south
    km = np.radians(deg) * 6371.0
    for lat0 in (0.0, 60.0):
        h, w = 400, int(400 / np.cos(np.radians(lat0)))
        y, x = np.mgrid[0:h, 0:w]
        dy = (y - h / 2) * km
        dx = (x - w / 2) * km * np.cos(np.radians(lat0))
        top = np.where(np.hypot(dx, dy) < 10, 9000.0, np.nan).astype(np.float32)
        halo = veil_halo(top, deg, 25.0, 0.06, lat_max=lat0 + h / 2 * deg)
        for d in (20.0, 50.0, 100.0):  # from the cloud's edge
            expected = 0.06 * np.exp(-d / 25.0)
            east = halo[h // 2, w // 2 + int((10 + d) / (km * np.cos(np.radians(lat0))))]
            north = halo[h // 2 - int((10 + d) / km), w // 2]
            for got in (east, north):
                assert abs(got - expected) < 0.12 * expected + 2e-4, (lat0, d, got, expected)
        assert halo[0, 0] < 1e-3 and abs(halo[h // 2, w // 2] - 0.06) < 1e-3


def test_the_high_clouds_without_an_optical_depth_get_the_builds_thin_tau():
    # a field of high-cloud pixels, half with a retrieved tau of 1 and half without one: the
    # veil is linear in thin_tau (the sheet of the pixels without one scales with it), and the
    # build's setting (veil_thin_tau) is the function's default
    from orbital_worlds.data.patch import DEFAULTS, veil_optical_depth

    top = np.full((64, 64), 9000.0, np.float32)
    tau = np.full((64, 64), np.nan, np.float32)
    tau[:, :32] = 1.0
    deg = 0.005
    v = {k: veil_optical_depth(top, tau, deg, thin_tau=k) for k in (0.0, 0.2, 0.4)}
    assert np.allclose(v[0.2], v[0.0] + 0.5 * (v[0.4] - v[0.0]), atol=1e-6)
    assert abs(float(v[0.4][32, 60]) - 0.4) < 1e-4 and abs(float(v[0.0][32, 4]) - 1.0) < 1e-4
    assert np.allclose(veil_optical_depth(top, tau, deg),
                       veil_optical_depth(top, tau, deg, thin_tau=DEFAULTS["veil_thin_tau"]))


def test_the_ocean_of_the_relief_leaves_out_the_basins_below_sea_level():
    from orbital_worlds.data.terrain import ocean_connected

    # a 1-degree global grid: an ocean (west), a strait one cell wide into a sea, a small basin
    # below sea level behind a ridge (as the Dead Sea; 2 x 2 cells at 30 N, ~4e4 km²) and a
    # large one (as the Caspian; 6 x 6 cells at 40 N, ~3e5 km²): the ocean and the sea joined,
    # the large basin a sea of its own, the small one not
    z = np.full((180, 360), 300, np.int16)
    z[:, :100] = -2000  # ocean
    z[100:120, 110:125] = -500  # a sea
    z[110, 100:110] = -30  # its strait
    z[59:61, 200:202] = -400  # the small basin (29-31 N)
    z[47:53, 250:256] = -28  # the large basin (37-43 N)
    ocean = ocean_connected(z)
    assert ocean[:, :100].all() and ocean[100:120, 110:125].all() and ocean[110, 105]
    assert not ocean[59:61, 200:202].any() and not ocean[0, 359]
    assert ocean[47:53, 250:256].all()
    # with no size for a sea of its own only the world ocean stays
    assert not ocean_connected(z, sea_km2=None)[47:53, 250:256].any()


def test_inland_water_reads_the_ocean_mask_else_the_elevation(tmp_path):
    from orbital_worlds.data.patch import inland_water
    from orbital_worlds.data.terrain import OCEAN_FILE

    # a 1-degree global grid: an ocean below 0 m everywhere but a lake below sea level at
    # 30-32 N, 10-12 E (cells 58-59, 190-191) and land at 300 m east of 12 E
    z = np.full((180, 360), -100, np.int16)
    z[50:70, 192:200] = 300
    z[58:60, 190:192] = -200
    np.save(tmp_path / "relief.npy", z)
    # without a mask: only above sea level is inland (the lake below it stays sea)
    no_mask = inland_water(tmp_path / "relief.npy", 32.0, 10.0, 8, 12, 0.5)
    assert not no_mask[:4, :4].any() and no_mask[:, 4:].any()
    ocean = np.ones_like(z, np.uint8)
    ocean[50:70, 192:200] = 0
    ocean[58:60, 190:192] = 0
    np.save(tmp_path / OCEAN_FILE, ocean)
    inland = inland_water(tmp_path / "relief.npy", 32.0, 10.0, 8, 12, 0.5)
    assert inland[:4, :4].all()  # the lake (rows 30-32 N, columns 10-12 E)
    assert inland[:, 4:].all() and not inland[4:, :4].any()


def test_the_land_cloud_test_keeps_grey_excess_and_drops_coloured_and_haze():
    from orbital_worlds.data.patch import DEFAULTS, land_cloud_weight, land_haze

    o = dict(DEFAULTS)
    sand = np.array([0.46, 0.32, 0.21], np.float32)
    rb = np.broadcast_to(sand, (64, 64, 3)).copy()
    # cumulus over 30 % of each pixel (white, 0.8) on every other block of 4 x 4: grey excess
    f = np.zeros((64, 64, 1), np.float32)
    f[(np.arange(64)[:, None] // 4 + np.arange(64)[None, :] // 4) % 2 == 0] = 0.3
    total = (1 - f) * rb + f * 0.8
    own = np.clip((total - rb) / (1 - rb), 0, 1)
    w = land_cloud_weight(total, own, o)
    assert w[f[..., 0] > 0].min() > 0.99
    # the earlier test (the day's saturation): the same cumulus over sand were taken away
    o_day = {**o, "land_cloud_test": "day_saturation"}
    assert land_cloud_weight(total, own, o_day)[f[..., 0] > 0].max() < 0.2
    # a brighter surface (x 1.15): the excess has the sand's colour, not cloud
    bright = rb * 1.15
    assert land_cloud_weight(bright, np.clip((bright - rb) / (1 - rb), 0, 1), o).max() < 0.05
    # an even haze of 0.02 over the sand is the background's offset; the cumulus field, with
    # clear gaps between its clouds, keeps its excess
    deg = 0.0044  # ~490 m: blocks of 16 pixels
    assert np.allclose(land_haze(rb + 0.02, rb, deg, o), 0.02, atol=1e-5)
    assert land_haze(total, rb, deg, o).max() < 1e-6
    assert np.allclose(land_haze(rb + 0.2, rb, deg, o), o["land_haze_max"])


def test_snow_on_high_ground_is_where_the_retrieval_sees_no_cloud_around():
    from orbital_worlds.data.patch import DEFAULTS, snow_without_cloud

    # texels of 1 km: a 4500 m ridge in columns 10-29 over 3000 m ground; a retrieved cloud at
    # row 5, column 20; the columns 25-29 come from another strip (the retrieval unknown)
    deg = 1.0 / 111.2
    relief = np.full((40, 40), 3000.0, np.float32)
    relief[:, 10:30] = 4500.0
    cloud = np.zeros((40, 40), bool)
    cloud[5, 20] = True
    known = np.ones(40, bool)
    known[25:] = False
    snow = snow_without_cloud(relief, cloud, known, deg, DEFAULTS)
    assert not snow[:, :10].any() and not snow[:, 30:].any()  # low ground: never snow
    assert not snow[:, 25:].any()  # nothing known there
    assert not snow[5, 20] and not snow[15, 20]  # within 10 km of the cloud
    assert snow[16, 20] and snow[39, 12]  # beyond 10 km of it, on the ridge
    assert not snow_without_cloud(relief, cloud, known, deg,
                                  {**DEFAULTS, "snow_elevation_m": 5000.0}).any()


def test_the_shallow_share_reads_the_bathymetry_averaged_over_a_coarse_texel(tmp_path):
    from orbital_worlds.data.patch import shallow_share

    # a 1-degree global grid of 1000 m deep sea with a reef (-5 m) in one cell at 30-31 N,
    # 10-11 E (row 59, column 190)
    z = np.full((180, 360), -1000, np.int16)
    z[59, 190] = -5
    np.save(tmp_path / "relief.npy", z)
    fine = shallow_share(tmp_path / "relief.npy", 32.0, 8.0, 16, 16, 0.25, 30.0)
    assert fine.max() > 0.5 and fine[:2].max() == 0  # the reef seen (bilinear); 31.5-32 N none
    # texels of 2 degrees: the reef's cell is a quarter of its texel's area
    coarse = shallow_share(tmp_path / "relief.npy", 32.0, 8.0, 2, 2, 2.0, 30.0)
    assert abs(coarse[0, 1] - 0.25) < 1e-6 and coarse[1].max() == 0 and coarse[0, 0] == 0
    assert shallow_share(tmp_path / "relief.npy", 32.0, 8.0, 16, 16, 0.25, 3.0).max() == 0
    # read by blocks of texels (OpenCV's remap takes < 32767 each way): the same share
    import orbital_worlds.data.patch as dp

    block = dp.REMAP_BLOCK
    try:
        dp.REMAP_BLOCK = 5
        np.testing.assert_array_equal(
            shallow_share(tmp_path / "relief.npy", 32.0, 8.0, 16, 16, 0.25, 30.0), fine)
        np.testing.assert_array_equal(
            shallow_share(tmp_path / "relief.npy", 32.0, 8.0, 2, 2, 2.0, 30.0), coarse)
    finally:
        dp.REMAP_BLOCK = block


def test_a_reef_brighter_than_the_sea_is_not_a_cloud_but_a_cloud_over_it_stays():
    from orbital_worlds.data.patch import shallow_bottom_clouds

    deg = 0.0044  # ~490 m
    h = w = 128
    yy, xx = np.mgrid[:h, :w]
    radius = np.hypot(yy - 64, xx - 64)
    reef = np.abs(radius - 40) < 1.5  # an atoll's rim, 3 texels wide
    water = np.ones((h, w), bool)
    own = np.zeros((h, w, 3), np.float32)
    own[reef] = 0.06  # the rim's excess, brighter on every day than the deep sea's background
    own[(np.abs(radius - 40) >= 1.5) & (np.abs(radius - 40) < 2.5)] = 0.03  # its bleed
    # a cumulus of ~1.5 km over the rim and the water beside it
    cloud = np.hypot(yy - 64, xx - 104) < 1.6
    own[cloud] = 0.4
    clear = np.where(np.abs(radius - 40) < 2.5, 0.06, 0.0)  # the month's clear days
    rule = {"km": 8.0, "margin_km": 1.0, "percentile": 75.0, "clear": clear}
    out = shallow_bottom_clouds(own, water, reef, deg, **rule)
    near = np.abs(radius - 40) < 2.5
    assert out[near & ~cloud].max() < 1e-6  # the rim and its bleed alone: no cloud
    assert out[cloud].min() > 0.35  # the cloud over it keeps its excess (0.4 - 0.06)
    assert np.array_equal(out[~near], own[~near])  # the deep sea untouched
    assert np.array_equal(shallow_bottom_clouds(own, water, np.zeros_like(reef), deg, **rule), own)


def test_a_deck_over_a_whole_shallow_sea_is_not_its_floor():
    # a deck over a shallow bank and the deep sea beside it: the day's 90th percentile over the
    # bank is the deck itself, and taking it off cut the clouds along every coast (off the
    # Netherlands on 2026-09-22 the own reflectance went from 0.36 to 0.01 at the 30 m line)
    from orbital_worlds.data.patch import shallow_bottom_clouds

    h = w = 128
    water = np.ones((h, w), bool)
    bank = np.zeros((h, w), bool)
    bank[:, :64] = True
    own = np.full((h, w, 3), 0.4, np.float32)
    rule = {"deg": 0.0044, "km": 8.0, "margin_km": 1.0, "percentile": 90.0}
    # the clear days see a dark floor: the deck stays whole
    out = shallow_bottom_clouds(own, water, bank, clear=np.zeros((h, w)), **rule)
    assert np.array_equal(out, own)
    # they see a bright one (0.05): the deck keeps its excess over it
    out = shallow_bottom_clouds(own, water, bank, clear=np.where(bank, 0.05, 0.0), **rule)
    assert np.allclose(out[:, :64], (0.4 - 0.05) / 0.95, atol=1e-3)
    assert np.array_equal(out[:, 66:], own[:, 66:])  # the deep sea, off the margin of 1 km
    # no clear days: a number bounds the floor (`shallow_level_max`)
    out = shallow_bottom_clouds(own, water, bank, clear=0.1, **rule)
    assert out.min() > 0.33


def test_download_lists_every_layer_with_its_box(monkeypatch, tmp_path):
    # the static and single-date layers (Blue Marble, cloud retrievals, sea ice, night lights,
    # the clear days) were appended after the jobs got their box: "not enough values to unpack"
    from orbital_worlds import cli
    from orbital_worlds.data import gibs

    calls = []

    def fake(root, layer, date, box, level=7, matrix="250m", ext="jpg", workers=4):
        calls.append((layer, date, list(box), level, ext))
        return {"tiles": 1, "new": 0, "missing": 0, "failed": []}

    monkeypatch.setattr(gibs, "download", fake)
    monkeypatch.setattr(gibs, "download_colormaps", lambda root: {})
    box = ["10", "12", "20", "22"]
    cli.main(["download", "--data", str(tmp_path), "--date", "2026-09-22", "--yes", "--box",
              *box, "--what",
              "viirs,bluemarble,water-mask,cloudprops,sea-ice,night-lights,clear-days",
              "--clear-span", "2026-09-20", "2026-09-21", "--satellites", "NOAA21"])
    layers = [c[0] for c in calls]
    assert gibs.BLUE_MARBLE in layers and gibs.SEA_ICE in layers and gibs.NIGHT_LIGHTS in layers
    assert gibs.CLOUD_TOP in layers and gibs.CLOUD_COT in layers
    assert [c[1] for c in calls if c[0] == gibs.true_colour("NOAA21")] == [
        "2026-09-22", "2026-09-20", "2026-09-21"]
    assert all(c[2] == [10.0, 12.0, 20.0, 22.0] for c in calls)
    assert [c for c in calls if c[0] == gibs.WATER_MASK] == [
        (gibs.WATER_MASK, "static", [10.0, 12.0, 20.0, 22.0], 8, "png")]


def test_static_layers_are_fetched_from_their_own_set_and_format(monkeypatch, tmp_path):
    # the Blue Marble (500 m set, served as .jpeg, stored as .jpg) and the water mask (250 m
    # set, PNG): the static URL had the Blue Marble's set and format written in
    from orbital_worlds.data import gibs

    urls = []
    monkeypatch.setattr(gibs, "fetch", lambda url, path: (urls.append((url, path)), ("new", 1))[1])
    gibs.download(tmp_path, gibs.BLUE_MARBLE, "static", [10.2, 10.4, 20.0, 20.2], 7, "500m", "jpg")
    gibs.download(tmp_path, gibs.WATER_MASK, "static", [10.2, 10.4, 20.0, 20.2], 8, "250m", "png")
    (bm_url, bm_path), (wm_url, wm_path) = urls
    assert bm_url.endswith("/BlueMarble_NextGeneration/default/500m/7/35/88.jpeg")
    assert bm_path.name == "35_88.jpg"
    assert wm_url.endswith("/MODIS_Water_Mask/default/250m/8/70/177.png")
    assert wm_path == tmp_path / "MODIS_Water_Mask" / "static" / "8" / "70_177.png"


def _dods(values):
    """A DAP2 binary response holding one float32 array."""
    flat = np.asarray(values, ">f4").ravel()
    head = b"Dataset {\n} x;\n\nData:\n" + np.array([flat.size, flat.size], ">u4").tobytes()
    return head + flat.tobytes()


def test_the_aerosol_is_fetched_without_the_species_the_aggregate_no_longer_serves(
        monkeypatch, tmp_path):  # fmt: skip
    # on 2026-12-19 NCCS's aggregate no longer served brexttau (the download failed with
    # "subsection not found"): the share is taken from the continental species it serves
    from orbital_worlds.data import aerosol as A

    served = ["totexttau", "totangstr", "suexttau", "ocexttau", "bcexttau", "niexttau",
              "ssexttau", "duexttau"]  # fmt: skip
    das = ("Attributes {\n    lon {\n    }\n    lat {\n    }\n    time {\n"
           '        String grads_size "26449";\n        String grads_min "01:30z01dec2017";\n'
           '        String grads_step "180mn";\n    }\n'
           + "".join(f"    {n} {{\n        String units \"1\";\n    }}\n" for n in served)
           + "}\n")  # fmt: skip
    assert A.variables(das) >= set(served) and "brexttau" not in A.variables(das)
    value = {"totexttau": 0.2, "totangstr": 1.1, "suexttau": 0.03, "ocexttau": 0.02,
             "bcexttau": 0.01, "niexttau": 0.04, "ssexttau": 0.06, "duexttau": 0.04}
    asked = []

    def get(url, timeout=120):
        if url.endswith(".das"):
            return das.encode()
        name = url.split("?")[1].split(".")[0]
        asked.append((name, url.split("[")[1].split("]")[0]))
        return _dods(np.full((1, A.NLAT, A.NLON), value[name]))

    monkeypatch.setattr(A, "_get", get)
    out = A.download(tmp_path, "2026-08-17T08:57:50Z")
    assert len(out) == 1
    name = next(iter(out))
    assert name == "aer-20260817_0730.npz"  # the mean centred at 07:30 is the nearest
    index = (datetime(2026, 8, 17, 7, 30) - datetime(2017, 12, 1, 1, 30)).total_seconds() // 10800
    assert {a[1] for a in asked} == {f"{int(index)}:{int(index)}"}
    assert "brexttau" not in {a[0] for a in asked}
    with np.load(tmp_path / "geosfp" / name) as z:
        assert np.allclose(z["continental"], 0.1 / 0.2) and np.allclose(z["aod550"], 0.2)
        assert "brexttau" not in z["species"].tolist() and "suexttau" in z["species"].tolist()
    # no continental species at all, or no total: an error naming them
    with pytest.raises(ValueError, match="does not serve"):
        A.served_species(das.replace("    suexttau {", "    x1 {").replace(
            "    ocexttau {", "    x2 {").replace("    bcexttau {", "    x3 {").replace(
            "    niexttau {", "    x4 {"))
    with pytest.raises(ValueError, match="totexttau"):
        A.served_species(das.replace("    totexttau {", "    other {"))


@pytest.mark.skipif(not os.environ.get("ORBITAL_WORLDS_NETWORK"),
                    reason="needs the network (ORBITAL_WORLDS_NETWORK=1)")
def test_geosfp_serves_the_fields_the_download_needs():
    from orbital_worlds.data import aerosol as A

    das = A._get(A.BASE + ".das").decode()
    cont, rest = A.served_species(das)
    first, step, count = A.time_axis(das)
    assert cont and rest and count > 0 and step.total_seconds() == 10800


def _water_mask_tiles(folder, water, row=4, col=84):
    # GIBS's water mask (level 8, PNG with a palette: 1 water (168, 248, 255), 0 black) over
    # the level-7 tile (row, col) from a bool (1024, 1024)
    folder.mkdir(parents=True, exist_ok=True)
    for a in range(2):
        for b in range(2):
            image = Image.fromarray(water[512 * a:512 * (a + 1), 512 * b:512 * (b + 1)]
                                    .astype(np.uint8), "P")  # fmt: skip
            image.putpalette([0, 0, 0, 168, 248, 255] + [0, 0, 0] * 254)
            image.save(folder / f"{2 * row + a}_{2 * col + b}.png")


def test_the_water_fraction_reads_gibs_water_mask_else_the_blue_marble(tmp_path):
    # the Blue Marble draws all land; GIBS's mask (level 8, ~250 m) a small lake of 20 x 20 of
    # its pixels (10 x 10 of the Blue Marble's) and the western quarter as sea. Without one of
    # the mask's tiles the Blue Marble's colour (no water) for that tile
    cv2.imwrite(str(tmp_path / "4_84.jpg"), np.full((512, 512, 3), (110, 150, 190), np.uint8))
    water = np.zeros((1024, 1024), bool)
    water[:, :256] = True
    water[600:620, 700:720] = True
    _water_mask_tiles(tmp_path / "mask" / "8", water)
    frac = water_fraction(tmp_path, [4], [84], 512, tmp_path / "mask" / "8")
    assert np.all(frac[:, :128] == 1.0) and frac[:, 130:].sum() == pytest.approx(100, abs=1)
    assert frac[300:310, 350:360].min() == 1.0
    assert water_fraction(tmp_path, [4], [84], 512).max() == 0.0  # the Blue Marble's colour
    (tmp_path / "mask" / "8" / "9_169.png").unlink()
    assert water_fraction(tmp_path, [4], [84], 512, tmp_path / "mask" / "8").max() == 0.0


def _lake_and_reef_tile(tmp_path, depth_west, ocean, lake=None, day_patches=()):
    # one polar tile (level 7, row 4: 81-78.75 N, columns 9 to 11.25 E) with a relief of 1/8
    # degree (`depth_west`: the sea floor (m, negative) west of 10.5 E, -500 m east of it;
    # `ocean`: whether it is open to the ocean); `lake` a bool (512, 512) of GIBS's water;
    # `day_patches`: (rows, columns, reflectance) painted on the day
    from orbital_worlds.data.terrain import OCEAN_FILE

    day, bm = tmp_path / "day" / "2026-09-22" / "7", tmp_path / "bm"
    day.mkdir(parents=True, exist_ok=True)
    bm.mkdir(exist_ok=True)

    def coded(reflectance):
        return np.interp(np.asarray(reflectance) / 1.1 * 255, STRETCH_IN, STRETCH_OUT).round()

    gain, offset = np.array([0.595, 0.579, 0.584]), np.array([0.056, 0.065, 0.071])
    land_bm = np.array([60, 80, 40])  # a dark forest
    land_day = gain * srgb_decode(land_bm / 255.0) + offset
    deep_day = np.array([0.013, 0.026, 0.044])
    clear = np.empty((512, 512, 3), np.uint8)
    total = np.empty((512, 512, 3))
    if lake is None:  # sea, and a strip of land at the eastern edge (the land's mapping)
        clear[:], total[:] = (10, 20, 50), deep_day
        clear[:, 470:], total[:, 470:] = land_bm, land_day
        water = np.ones((512, 512), bool)
        water[:, 474:] = False  # GIBS's coast 4 px east of the Blue Marble's
    else:  # all land in the Blue Marble, a lake in GIBS's mask
        clear[:], total[:] = land_bm, land_day
        water = lake
    for rows, cols, value in day_patches:
        total[rows, cols] = value
    for folder, image in ((day, coded(total).astype(np.uint8)), (bm, clear)):
        cv2.imwrite(str(folder / "4_84.png"), image[..., ::-1])
        (folder / "4_84.png").replace(folder / "4_84.jpg")
    _water_mask_tiles(tmp_path / "mask" / "8", cv2.resize(water.astype(np.uint8), (1024, 1024),
                                                          interpolation=cv2.INTER_NEAREST) > 0)
    z = np.full((1440, 2880), -500, np.int16)
    z[:, 1512:1524] = depth_west  # 9 to 10.5 E
    if lake is not None:
        z[:] = 300
    np.save(tmp_path / "relief.npy", z)
    np.save(tmp_path / OCEAN_FILE, np.full(z.shape, 1 if ocean else 0, np.uint8))
    lin = srgb_decode(np.arange(256) / 255.0)[:, None]
    return day, bm, {"tile_px": 512, "terrain": tmp_path / "relief.npy",
                     "water_tiles": tmp_path / "mask" / "8"}, land_day, lin, gain, offset


def _read(out):
    own = srgb_decode(cv2.imread(str(out / "own.png"))[..., ::-1] / 255.0)
    surface = srgb_decode(cv2.imread(str(out / "surface.png"))[..., ::-1] / 255.0)
    fractions = cv2.imread(str(out / "fractions.png"))[..., ::-1] / 255.0
    return own, surface, fractions


def test_a_lake_off_the_ocean_is_water_with_its_glint_and_the_days_colour(tmp_path):
    # a round lake of greenish water (the Dead Sea, a boreal lake) in a forest the Blue Marble
    # draws whole (it misses the lake), its northern third turbid (+0.006 on the day); GIBS's
    # water mask has it. A cloud over its eastern part. As water (the default): its share of
    # open water (the renderer's glint); its colour the deep ocean's plus the day's excess
    # over its darkest water (the air's path is the renderer's; the day's 8-bit codes are
    # coarse at these levels), the deep ocean's under the
    # cloud, which stays cloud; its relief not flattened to 0 m. As land (the earlier rule):
    # no glint
    from orbital_worlds.data.patch import build_patch

    yy, xx = np.mgrid[:512, :512]
    lake = (yy - 256) ** 2 + (xx - 256) ** 2 < 120**2
    lake_rgb = np.array([0.03, 0.06, 0.05])
    cloud = lake & (xx > 330)
    turbid = lake & (yy < 176)
    day, bm, kw, land_day, lin, gain, offset = _lake_and_reef_tile(
        tmp_path, 0, False, lake, [(lake, slice(None), lake_rgb),
                                   (turbid, slice(None), lake_rgb + 0.006),
                                   (cloud, slice(None), 0.5)])
    box = [79.0, 80.5, 9.5, 11.0]
    meta = build_patch(day, box, tmp_path / "water", bm, **kw)
    own, surface, fractions = _read(tmp_path / "water")
    clear_lake = lake & (xx < 300) & ((yy - 256) ** 2 + (xx - 256) ** 2 < 100**2)
    assert fractions[..., 0][clear_lake].min() > 0.99 and fractions[..., 0][~lake].max() == 0
    deep = np.array([0.002, 0.007, 0.022])
    clear_lake &= yy > 180
    assert np.allclose(np.median(surface[clear_lake], axis=0), deep, atol=0.003)
    excess = np.median(surface[turbid & (xx < 300) & (yy > 150)], axis=0) - deep
    assert np.all((excess > 0.003) & (excess < 0.009))
    assert np.allclose(np.median(surface[cloud & (xx > 345)], axis=0), deep, atol=0.003)
    assert own[clear_lake].max() < 0.01
    assert own[cloud & (xx > 345)].min() > 0.4  # the cloud over the lake stays cloud
    assert meta["inland_water_fraction"] == pytest.approx(lake.mean(), abs=0.01)
    relief = np.load(tmp_path / "water" / "terrain.npy").astype(np.float32)
    assert relief[lake].min() > 250  # the lake at the relief's level, not at 0 m
    # the earlier rule (with the month's composite, here the day itself): drawn as land
    comp = tmp_path / "comp"
    comp.mkdir()
    shutil.copy(day / "4_84.jpg", comp / "4_84.jpg")
    cv2.imwrite(str(comp / "4_84.days.png"), np.full((512, 512), 10, np.uint8))
    build_patch(day, box, tmp_path / "land", bm, inland_water="land", clear_composite=comp, **kw)
    _, _, fractions = _read(tmp_path / "land")
    assert fractions[..., 0][clear_lake].max() == 0  # no glint


def test_a_lakes_green_evaporation_ponds_keep_their_colour_a_grey_cloud_does_not(tmp_path):
    # a dark lake (0.03, 0.06, 0.05 on the day) whose southern part is green evaporation
    # ponds, +(0.08, 0.096, 0.052): an excess of saturation 0.46, as the Dead Sea's ponds on
    # 2026-09-22 (median 0.42), and a grey cloud (0.5) over its north-east; the month's
    # composite is the day itself. The ponds keep their colour (the deep ocean's plus their
    # excess); the land's chroma test (0.3, 0.6) took half of it for cloud. The cloud's
    # excess is grey: the lake under it is the deep ocean's
    from orbital_worlds.data.patch import build_patch, luma

    yy, xx = np.mgrid[:512, :512]
    lake = (yy - 256) ** 2 + (xx - 256) ** 2 < 120**2
    lake_rgb = np.array([0.03, 0.06, 0.05])
    green = np.array([0.08, 0.096, 0.052])
    ponds = lake & (yy > 300)
    cloud = lake & (yy < 230) & (xx > 300)
    day, bm, kw, *_ = _lake_and_reef_tile(
        tmp_path, 0, False, lake, [(lake, slice(None), lake_rgb),
                                   (ponds, slice(None), lake_rgb + green),
                                   (cloud, slice(None), 0.5)])
    comp = tmp_path / "comp"
    comp.mkdir()
    shutil.copy(day / "4_84.jpg", comp / "4_84.jpg")
    cv2.imwrite(str(comp / "4_84.days.png"), np.full((512, 512), 10, np.uint8))
    box = [79.0, 80.5, 9.5, 11.0]
    deep = np.array([0.002, 0.007, 0.022])
    inner = ((yy - 256) ** 2 + (xx - 256) ** 2 < 105**2)
    on_ponds = ponds & inner & (yy > 315)
    excess = {}
    for name, chroma in (("lake", None), ("land", (0.3, 0.6))):
        extra = {} if chroma is None else {"lake_excess_chroma": chroma}
        build_patch(day, box, tmp_path / name, bm, clear_composite=comp, **kw, **extra)
        _, surface, _ = _read(tmp_path / name)
        excess[name] = np.median(surface[on_ponds], axis=0) - deep
        if chroma is None:
            assert np.allclose(np.median(surface[cloud & inner & (xx > 315)], axis=0), deep,
                               atol=0.003)  # fmt: skip
    assert np.allclose(excess["lake"], green, atol=0.012)
    assert luma(excess["land"]) < 0.75 * luma(excess["lake"])


def test_a_coloured_excess_over_a_shallow_sea_floor_is_its_bottom_not_cloud(tmp_path):
    # a deep ocean, a reef's turquoise (0.04, 0.09, 0.08) on a strip of rows, over a sea floor
    # 10 m deep west of 10.5 E and 500 m deep east of it (then land); a grey cloud on a
    # third strip over the shallow floor. Over the shallow floor the turquoise is surface
    # (its excess over the deep sea added to the deep ocean's surface, no cloud); the grey stays
    # cloud; over the deep floor the turquoise stays as before (cloud: a coloured haze of dust
    # over the deep sea)
    from orbital_worlds.data.patch import build_patch

    reef = np.array([0.04, 0.09, 0.08])
    rows_reef, rows_cloud = slice(100, 116), slice(300, 316)
    day, bm, kw, *_ = _lake_and_reef_tile(
        tmp_path, -10, True, None, [(rows_reef, slice(None), reef),
                                    (rows_cloud, slice(0, 300), 0.4)])
    box = [79.0, 80.5, 9.5, 11.0]
    # this rule alone: the floor's 90th percentile (`shallow_depth_m`) is tested above
    meta = build_patch(day, box, tmp_path / "out", bm, shallow_depth_m=0, **kw)
    own, surface, _ = _read(tmp_path / "out")
    shallow_cols, deep_cols = slice(20, 300), slice(380, 450)
    on_reef = (slice(103, 113), shallow_cols)
    assert own[on_reef].max() < 0.01
    # the deep ocean's surface plus the reef's excess over the deep sea on the day
    expected = np.array([0.002, 0.007, 0.022]) + reef - [0.013, 0.026, 0.044]
    assert np.allclose(np.median(surface[on_reef].reshape(-1, 3), axis=0), expected, atol=0.004)
    assert own[103:113, deep_cols].mean() > 0.02  # deep: unchanged, the excess is own
    assert own[303:313, 20:280].min() > 0.3  # the grey cloud over the shallows
    assert 0.0 < meta["shallow_sea_fraction"] < 0.05
    # water in GIBS's mask the Blue Marble draws as land: the clear ocean, not its land's colour
    assert np.allclose(np.median(surface[200:290, 471:473].reshape(-1, 3), axis=0),
                       [0.002, 0.007, 0.022], atol=0.003)  # fmt: skip
    meta = build_patch(day, box, tmp_path / "off", bm, shallow_depth=None, shallow_depth_m=0,
                       **kw)
    own, _, _ = _read(tmp_path / "off")
    assert own[on_reef].mean() > 0.02  # the earlier rule: the reef taken for cloud
