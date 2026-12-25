"""The MODIS NBAR (orbital_worlds.data.nbar): the product of a day, the COG reader by ranges,
the resampling from the sinusoidal grid and the land's albedo made from it."""

import json
import math
import struct
import zlib

import cv2
import numpy as np
import pytest

from orbital_worlds.data import nbar
from orbital_worlds.data.patch import STRETCH_IN, STRETCH_OUT, srgb_decode


def test_the_product_of_a_day_is_the_one_centred_on_it():
    assert nbar.product_id("2026-09-22") == "A2026265"
    assert nbar.product_id("2024-01-01") == "A2024001"
    assert nbar.tile_name("MCD43A4.A2026265.h10v04.061.2026274195530") == "h10v04"
    assert nbar.pixel_km(2400) == pytest.approx(0.4633, abs=1e-4)
    assert nbar.pixel_km(600) == pytest.approx(1.8532, abs=1e-4)
    found = {600: "a", 1200: "b"}
    assert nbar.choose(found, 2.6) == "a" and nbar.choose(found, 0.3) == "b"
    assert nbar.choose(found, 1.0) == "b" and nbar.choose({}, 1.0) is None


def _tiff(images, tile, dtype):
    """A little-endian tiled TIFF of `images` (full image, then overviews), deflate; the tile
    at index 1 of the first image left sparse (no bytes)."""
    bits, kind = {np.dtype("<i2"): (16, 2), np.dtype("u1"): (8, 1)}[np.dtype(dtype)]
    tiles = []  # per image: its tiles' compressed bytes (None: sparse)
    for i, image in enumerate(images):
        h, w = image.shape
        across, down = math.ceil(w / tile), math.ceil(h / tile)
        pad = np.zeros((down * tile, across * tile), dtype)
        pad[:h, :w] = image
        tiles.append([None if (i == 0 and k == 1) else zlib.compress(np.ascontiguousarray(
            pad[k // across * tile:(k // across + 1) * tile,
                k % across * tile:(k % across + 1) * tile]).tobytes())
            for k in range(across * down)])  # fmt: skip
    sizes = [2 + 12 * 10 + 4 + (8 * len(t) if len(t) > 1 else 0) for t in tiles]
    at = [8 + sum(sizes[:i]) for i in range(len(images))]
    data_at = 8 + sum(sizes)
    out, data = bytearray(b"II*\x00" + struct.pack("<I", at[0])), bytearray()
    for i, (image, blobs) in enumerate(zip(images, tiles, strict=True)):
        offsets = [0 if b is None else data_at + len(data) + sum(
            len(x) for x in blobs[:k] if x is not None) for k, b in enumerate(blobs)]  # fmt: skip
        counts = [0 if b is None else len(b) for b in blobs]
        data += b"".join(b for b in blobs if b is not None)
        extra_at = at[i] + 2 + 12 * 10 + 4
        body, extra = bytearray(struct.pack("<H", 10)), bytearray()
        h, w = image.shape
        for tag, values in ((256, [w]), (257, [h]), (258, [bits]), (259, [8]), (277, [1]),
                            (322, [tile]), (323, [tile]), (324, offsets), (325, counts),
                            (339, [kind])):  # fmt: skip
            if tag in (324, 325):
                raw = struct.pack(f"<{len(values)}I", *values)
                if len(raw) > 4:
                    body += struct.pack("<HHII", tag, 4, len(values), extra_at + len(extra))
                    extra += raw
                else:
                    body += struct.pack("<HHI", tag, 4, 1) + raw
            else:
                body += struct.pack("<HHIHH", tag, 3, 1, values[0], 0)
        body += struct.pack("<I", at[i + 1] if i + 1 < len(images) else 0)
        out += body + extra
    assert len(out) == data_at
    return bytes(out + data)


def test_the_cog_reader_takes_the_overview_asked_for(monkeypatch):
    rng = np.random.default_rng(0)
    full = rng.integers(0, 10000, (40, 40)).astype("<i2")
    over = rng.integers(0, 10000, (20, 20)).astype("<i2")
    blob = _tiff([full, over], 16, "<i2")
    calls = []

    def fake(url, token, start, length, retries=5):
        calls.append(length)
        return blob[start:start + length]

    monkeypatch.setattr(nbar, "_range", fake)
    cog = nbar.Cog("mem", None, head=64)  # a short head: the reader extends it
    assert np.array_equal(cog.read(20, nbar.FILL), over)
    got = nbar.Cog("mem", None, head=64).read(40, nbar.FILL)
    want = full.copy()
    want[0:16, 16:32] = nbar.FILL  # the sparse tile: all fill
    assert np.array_equal(got, want)
    with pytest.raises(ValueError):
        cog.read(30, nbar.FILL)
    qa = rng.integers(0, 3, (40, 40)).astype("u1")
    blob = _tiff([qa], 16, "u1")
    got = nbar.Cog("mem", None).read(40, nbar.QA_FILL)
    assert got.dtype == np.uint8 and np.array_equal(got[16:], qa[16:])


def _folder(path, tiles, n):
    """A downloaded day of `tiles` {(h, v): (nbar (3, n, n), qa (3, n, n))}."""
    path.mkdir(parents=True)
    for (h, v), (values, qa) in tiles.items():
        np.savez(path / f"h{h:02d}v{v:02d}.npz", nbar=values.astype(np.int16),
                 qa=qa.astype(np.uint8))  # fmt: skip
    (path / "index.json").write_text(json.dumps({"px": n}), encoding="utf-8")
    return path


def test_the_grid_puts_each_pixel_where_the_sinusoidal_projection_says(tmp_path):
    # one tile (h19v04: 40-50 N, east of 0 E) of a field linear in the sinusoidal x, red =
    # 10 x column, green = 10 x row; a block of bad quality; its neighbours not downloaded
    n = 60
    col, row = np.meshgrid(np.arange(n), np.arange(n))
    values = np.stack([10 * col + 100, 10 * row + 100, np.full((n, n), 500)])
    qa = np.zeros((3, n, n))
    qa[2, 40:, 40:] = 2  # bad in the blue: the pixel invalid
    path = _folder(tmp_path / "600", {(19, 4): (values, qa)}, n)
    step = nbar.TILE_M / n
    deg = 0.1  # 11 km texels on 18.5 km pixels: bilinear
    lat_max, lon_min, h, w = 49.0, 12.0, 60, 60
    out = nbar.grid(path, lat_max, lon_min, h, w, deg)
    lat = np.radians(lat_max - (np.arange(h) + 0.5) * deg)[:, None]
    lon = np.radians(lon_min + (np.arange(w) + 0.5) * deg)[None, :]
    fx = (nbar.R_SPHERE * lon * np.cos(lat) + 18 * nbar.TILE_M) / step - 0.5 - 19 * n
    fy = (9 * nbar.TILE_M - nbar.R_SPHERE * lat) / step - 0.5 - 4 * n + 0 * fx
    inside = (fx >= 0) & (fx <= n - 1) & (fy >= 0) & (fy <= n - 1)
    ok = inside & (fx < 39) & (fy < 39)
    assert ok.sum() > 1000
    assert np.allclose(out[..., 0][ok], (10 * fx[ok] + 100) * 1e-4, atol=1e-6)
    assert np.allclose(out[..., 1][ok], (10 * fy[ok] + 100) * 1e-4, atol=1e-6)
    assert np.isnan(out[(fx > 41) & (fy > 41) & inside]).all()  # the bad block
    assert np.isnan(out[(fx < -1) | (fy < -1)]).all()  # beyond the tile: none there
    # texels larger than the pixel: an area mean of samples (each the nearest pixel)
    coarse = nbar.grid(path, lat_max, lon_min, 12, 12, 0.5)
    lat = np.radians(lat_max - (np.arange(12) + 0.5) * 0.5)[:, None]
    lon = np.radians(lon_min + (np.arange(12) + 0.5) * 0.5)[None, :]
    fx = (nbar.R_SPHERE * lon * np.cos(lat) + 18 * nbar.TILE_M) / step - 0.5 - 19 * n
    ok = np.isfinite(coarse[..., 0]) & (fx > 3) & (fx < 36)
    assert ok.sum() > 20
    assert np.abs(coarse[..., 0][ok] - (10 * fx[ok] + 100) * 1e-4).max() < 10e-4  # a pixel


def test_the_albedo_takes_the_level_of_the_nbar_and_the_texture_of_the_surface():
    rng = np.random.default_rng(3)
    h = w = 200
    km = 0.25  # texels of 250 m: a texture below 500 m to keep
    surface = (0.1 * np.exp(0.2 * rng.standard_normal((h, w, 1)))
               * np.array([1.0, 1.2, 0.8])).astype(np.float32)  # fmt: skip
    level = np.array([0.12, 0.10, 0.06], np.float32)
    grid = np.broadcast_to(level, (h, w, 3)).copy()
    grid[:, 150:] = np.nan  # a gap: the surface scaled to the NBAR around it
    out, stats = nbar.albedo(surface, grid, km, 4.0)
    base = cv2.GaussianBlur(surface, (0, 0), 0.5 / km)
    texture = np.clip(surface / base, 0.7, 1.4)
    assert np.allclose(out[:, :130], (level * texture)[:, :130], rtol=1e-4)
    # in the gap: the surface times its gain onto the NBAR (here 1.2, 0.833, 0.75)
    gain = level / np.array([0.1, 0.12, 0.08]) / np.exp(0.02)  # E[exp(0.2 N)] = e^0.02
    ratio = (out[:, 170:] / surface[:, 170:]).reshape(-1, 3).mean(axis=0)
    assert np.allclose(ratio, gain, rtol=0.05)
    assert np.allclose(stats["gap_gain_median"], gain, rtol=0.05)
    # texels larger than the texture's scale: the NBAR alone where valid
    out, _ = nbar.albedo(surface, grid, 2.6, 4.0)
    assert np.allclose(out[:, :130], level, rtol=1e-5)


def test_a_patch_with_the_nbar_changes_the_land_alone(tmp_path):
    # the polar tile of test_data's ice test (ice, desert, sea from west to east) with an NBAR
    # day over it (the sinusoidal tiles h18v00 and h18v01 meet at 80 N): the desert takes the
    # NBAR's level; the ice, the sea and the clouds' own reflectance stay as they were
    from orbital_worlds.data.patch import build_patch

    day, bm = tmp_path / "day" / "2026-09-22" / "7", tmp_path / "bm"
    day.mkdir(parents=True)
    bm.mkdir()

    def coded(reflectance):
        return np.interp(np.asarray(reflectance) / 1.1 * 255, STRETCH_IN, STRETCH_OUT).round()

    gain, offset = np.array([0.595, 0.579, 0.584]), np.array([0.056, 0.065, 0.071])
    desert_bm = np.array([180, 140, 100])
    desert_day = coded(gain * srgb_decode(desert_bm / 255.0) + offset)
    tile = np.empty((512, 512, 3), np.uint8)
    tile[:, :128], tile[:, 128:384], tile[:, 384:] = coded(0.9), desert_day, coded(0.05)
    tile[200:260, 200:260] = coded(0.7)  # a cloud over the desert
    clear = np.empty((512, 512, 3), np.uint8)
    clear[:, :128], clear[:, 128:384], clear[:, 384:] = 245, desert_bm, (10, 20, 50)
    for folder, image in ((day, tile), (bm, clear)):
        cv2.imwrite(str(folder / "4_84.png"), image[..., ::-1])
        (folder / "4_84.png").rename(folder / "4_84.jpg")
    box = [79.0, 80.5, 10.0, 11.0]
    n = 60
    level = np.array([2000, 1500, 900])
    tiles = {(18, v): (np.broadcast_to(level[:, None, None], (3, n, n)), np.zeros((3, n, n)))
             for v in (0, 1)}  # fmt: skip
    path = _folder(tmp_path / "mcd43a4" / "2026-09-22" / "600", tiles, n)
    outs = {}
    for name, kw in (("gibs", {}), ("nbar", {"nbar": {600: path}})):
        out = tmp_path / name
        meta = build_patch(day, box, out, bm, tile_px=64, **kw)
        surface = srgb_decode(cv2.imread(str(out / "surface.png"))[..., ::-1] / 255.0)
        own = cv2.imread(str(out / "own.png"))
        outs[name] = surface, own, meta
    (s0, own0, m0), (s1, own1, m1) = outs["gibs"], outs["nbar"]
    assert m0["nbar"] is None and m1["nbar"]["product"] == "A2026265"
    assert m1["nbar"]["land_valid_fraction"] > 0.9
    desert = (slice(None), slice(24, 40))
    assert np.allclose(s1[desert].reshape(-1, 3).mean(0), level * 1e-4, atol=0.01)
    assert not np.allclose(s0[desert].reshape(-1, 3).mean(0), level * 1e-4, atol=0.01)
    assert np.array_equal(s1[:, :14], s0[:, :14])  # the ice
    assert np.array_equal(s1[:, 50:], s0[:, 50:])  # the sea
    assert np.array_equal(own1, own0)  # the clouds' background stays GIBS's
