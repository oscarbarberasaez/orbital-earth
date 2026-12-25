"""Command line: `orbital-worlds <command> ...` (or `python -m orbital_worlds`).

    download     the inputs of a date: NASA GIBS tiles (VIIRS, the Blue Marble, the water
                 mask, the cloud retrievals, sea ice, night lights), the ETOPO relief,
                 CelesTrak elements, OSI SAF sea-ice concentration, GFS winds, GEOS-FP
                 aerosol and MODIS NBAR
    clear        clear-sky composite of the downloaded days
    terrain      decode the ETOPO GeoTIFF for the builders
    globe        build the global product of a date
    tiles        build the tiled product (the whole globe at full resolution, in blocks)
    patch        build a regional patch over a box
    scene-patch  build the patch of the ground a list of cameras sees
    render       render a view (PNG and optionally the HDR radiance)
    environment  the light from the Earth at a point, as an HDR dome (earthshine)
    environments the maps of the Earth's light along a run (a plan of orbital_worlds.stage)
    serve        the Earth's light and the Earth on request, for engines without PyTorch
    checksums    write or verify the SHA-256 manifest of a data folder or a product

Data layout under --data: see orbital_worlds.data.layout.
"""

import argparse
import json
import sys
from datetime import date as Date
from datetime import timedelta
from pathlib import Path

import numpy as np


def camera_from_dict(d):
    """A frames.Camera from a JSON dict: {"position", "rotation", "K", "width", "height",
    "frame"} or {"over": [lat, lon, altitude_m], "look_at": [lat, lon], "width", "height",
    "hfov_deg"}."""
    from .frames import Camera

    if "over" in d:
        return Camera.over(*d["over"], *d["look_at"], d["width"], d["height"], d["hfov_deg"])
    return Camera(d["position"], d["rotation"], d["K"], d["width"], d["height"],
                  d.get("frame", "ecef"))  # fmt: skip


def cmd_moon_download(a):
    from .moon.sources import files

    _download(files(), a)


def cmd_mars_download(a):
    from .mars.sources import files

    _download(files(), a)


def _download(files, a):
    import subprocess

    raw = Path(a.raw).expanduser()
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in files.items():
        if a.list:
            print(url)
        elif not (raw / name).exists():  # (gigabytes: curl resumes where it was)
            print(name, flush=True)
            part = raw / (name + ".part")
            part.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", "-o", str(part), url],
                           check=True)  # fmt: skip
            part.replace(raw / name)


def cmd_moon_build(a):
    from .moon.sources import build_moon

    build_moon(Path(a.raw).expanduser(), Path(a.output).expanduser(), a.workers,
               log=lambda *x: print(*x, flush=True))  # fmt: skip


def cmd_mars_build(a):
    from .mars.sources import build_mars, build_weather

    make = build_weather if a.weather else build_mars
    make(Path(a.raw).expanduser(), Path(a.output).expanduser(), a.workers,
         log=lambda *x: print(*x, flush=True))  # fmt: skip


def _days(first, last):
    d, end = Date.fromisoformat(first), Date.fromisoformat(last)
    while d <= end:
        yield d.isoformat()
        d += timedelta(days=1)


def cmd_download(a):
    from .data import celestrak, gibs, terrain
    from .data.layout import Inputs, month_span

    what = set(a.what.split(","))
    box = a.box or [-90.0, 90.0, -180.0, 180.0]
    root = Path(a.data).expanduser()
    span = tuple(a.clear_span) if a.clear_span else month_span(a.date)
    jobs = []
    if "viirs" in what:
        jobs += [(gibs.true_colour(s), a.date, gibs.LEVEL, "250m", "jpg") for s in a.satellites]
    if "viirs" in what and a.at:
        # the strip of the next or previous day that a render at `at` needs (seams.day_seam)
        from .data.seams import day_seam
        from .frames import as_utc

        seam = day_seam(a.date, as_utc(a.at))
        if seam is not None:
            other, lon, side = seam
            strip_box = [box[0], box[1], max(box[2], lon), box[3]] if side == "east" else [
                box[0], box[1], box[2], min(box[3], lon)]
            jobs += [(gibs.true_colour(s), other, gibs.LEVEL, "250m", "jpg", strip_box)
                     for s in a.satellites]  # fmt: skip
    if "bluemarble" in what:
        jobs.append((gibs.BLUE_MARBLE, "static", gibs.LEVEL, "500m", "jpg"))
    if "water-mask" in what:
        jobs.append((gibs.WATER_MASK, "static", gibs.WATER_MASK_LEVEL, "250m", "png"))
    if "cloudprops" in what:
        jobs += [(layer, a.date, 6, "1km", "png") for layer in (gibs.CLOUD_TOP, gibs.CLOUD_COT)]
    if "sea-ice" in what:
        jobs.append((gibs.SEA_ICE, a.date, gibs.SEA_ICE_LEVEL, "1km", "png"))
    if "night-lights" in what:
        jobs.append((gibs.NIGHT_LIGHTS, gibs.NIGHT_LIGHTS_DATE, gibs.NIGHT_LIGHTS_LEVEL, "500m",
                     "png"))  # fmt: skip
    if "clear-days" in what:
        jobs += [(gibs.true_colour(a.satellites[0]), d, gibs.LEVEL, "250m", "jpg")
                 for d in _days(*span)]  # fmt: skip
    # every layer over `box` unless it has its own (the other day's strip): (layer, date,
    # level, matrix, ext, box)
    jobs = [job if len(job) == 6 else (*job, box) for job in jobs]
    tiles_total = sum(gibs.estimate(b, level)[0] for _, _, level, _, _, b in jobs)
    kb = {gibs.WATER_MASK: 3.0}  # kB a tile: the water mask's PNGs are small
    mb = sum(gibs.estimate(b, level, kb.get(layer, 36.0 if ext == "jpg" else 70.0))[1]
             for layer, _, level, _, ext, b in jobs)  # fmt: skip
    print(f"{len(jobs)} GIBS layer-days, {tiles_total} tiles, ~{mb:.0f} MB"
          + (" + ETOPO 2022 (~1.6 GB)" if "etopo" in what else "")
          + (" + TLE" if "tle" in what else "")
          + (" + OSI SAF sea ice (~17 MB)" if "sea-ice-conc" in what else "")
          + (" + GFS winds (~15 MB)" if "winds" in what else "")
          + (" + GEOS-FP aerosol (~27 MB)" if "aerosol" in what and a.at else "")
          + (f" + MODIS NBAR at {a.nbar_px} px (~0.2 GB at 600, ~0.8 GB at 1200)"
             if "nbar" in what else ""))  # fmt: skip
    if not a.yes and input("download? [y/N] ").strip().lower() != "y":
        return
    for layer, date, level, matrix, ext, b in jobs:
        entry = gibs.download(root / "gibs", layer, date, b, level, matrix, ext, a.workers)
        print(f"{layer} {date}: {entry['tiles']} tiles, {entry['new']} new, "
              f"{entry['missing']} missing, {len(entry['failed'])} failed")
    if "cloudprops" in what:
        print("colormaps", gibs.download_colormaps(root / "gibs"))
    if "etopo" in what:
        tif = root / "etopo" / Path(terrain.URL).name
        tif.parent.mkdir(parents=True, exist_ok=True)
        print("ETOPO", gibs.fetch(terrain.URL, tif)[0])
    if "tle" in what:
        print("TLE", [str(p) for p in celestrak.download(root / "tle")])
    if "sea-ice-conc" in what:
        from .data import seaice

        print("OSI SAF sea-ice concentration", seaice.download(root, a.date))
    if "winds" in what:
        from .data import winds

        print("GFS winds", winds.download(root, a.date))
        try:
            print("prepared", winds.prepare(root, a.date))
        except ImportError:
            print("decoding the GRIB2 files needs `eccodes` (pip install eccodes): then "
                  "orbital_worlds.data.winds.prepare(root, date)")
    if "aerosol" in what:
        if a.at:
            from .data import aerosol

            print("GEOS-FP aerosol", aerosol.download(root, a.at))
        else:
            print("aerosol: the day's optical depth is that of the renders' instant (--at)")
    if "nbar" in what:
        from .data import nbar

        for px in a.nbar_px:
            print(f"MODIS NBAR {nbar.product_id(a.date)} at {px} px",
                  nbar.download(root, a.date, px))
    del Inputs


def cmd_clear(a):
    from .data import clear, gibs
    from .data.layout import month_span

    root = Path(a.data).expanduser()
    first, last = a.span or month_span(a.date)
    layer = gibs.true_colour(a.satellite)
    days = [root / "gibs" / layer / d / str(gibs.LEVEL) for d in _days(first, last)]
    days = [d for d in days if d.exists()]
    if not days:
        raise SystemExit("no downloaded day in the span (download --what clear-days)")
    out = root / "clear" / layer / f"{first}_{last}"
    print(json.dumps(clear.build(days, out, a.quantile, a.workers)["tiles"]))


def cmd_terrain(a):
    from .data import terrain

    root = Path(a.data).expanduser()
    tif = Path(a.tif) if a.tif else root / "etopo" / Path(terrain.URL).name
    print(json.dumps(terrain.prepare(tif, root / "etopo" / terrain.FILE)["shape"]))
    print(json.dumps({"ocean_share": terrain.prepare_ocean(root / "etopo" / terrain.FILE)}))


def _inputs(a):
    from .data.layout import Inputs

    return Inputs(a.data, a.date, a.satellite, tuple(a.clear_span) if a.clear_span else None)


def cmd_globe(a):
    from .data.globe import build_globe

    meta = build_globe(_inputs(a), a.output, a.tile_px, merge=not a.no_merge, at=a.at)
    print(json.dumps({k: meta[k] for k in ("shape", "deg_per_px", "own_luminance")}))


def cmd_tiles(a):
    from .data.tiles import build_tiles

    index = build_tiles(_inputs(a), a.output, a.globe, at=a.at, workers=a.workers)
    print(json.dumps({k: index[k] for k in ("rows", "cols", "block_deg", "seconds")}))


def cmd_patch(a):
    from .data.patch import build_patch

    inputs = _inputs(a)
    tle, merge_tiles, merge_tles = (None, [], []) if a.no_merge else inputs.merge()
    meta = build_patch(inputs.tiles(), a.box, a.output, inputs.blue_marble,
                       clear_composite=inputs.clear, terrain=inputs.terrain,
                       cloud_props=inputs.cloud_props, cloud_props_date=inputs.day, tle=tle,
                       merge_tiles=merge_tiles, merge_tles=merge_tles, day=inputs.day,
                       tile_px=a.tile_px, sea_ice_tiles=inputs.sea_ice,
                       sea_ice_conc=inputs.sea_ice_conc, nbar=inputs.nbar,
                       water_tiles=inputs.water_mask)  # fmt: skip
    print(json.dumps({k: meta[k] for k in ("box_deg", "shape", "deg_per_px")}))


def cmd_scene_patch(a):
    from .data.scene import build_scene_patch

    spec = json.loads(Path(a.views).read_text(encoding="utf-8"))
    views = [(camera_from_dict(v["camera"]), v["utc"]) for v in spec]
    meta = build_scene_patch(views, _inputs(a), a.output, a.max_mpx, a.step_px, a.margin_deg,
                             merge=not a.no_merge)  # fmt: skip
    if meta is None:
        raise SystemExit("no view sees the ground: no patch needed")
    print(json.dumps({k: meta[k] for k in ("box_deg", "shape", "deg_per_px")}))


def cmd_render(a):
    import cv2

    from .render import EarthRenderer

    camera = camera_from_dict(json.loads(Path(a.camera).read_text(encoding="utf-8")))
    from .radiometry import CameraModel

    renderer = EarthRenderer(a.globe, a.patch, memory_fraction=a.memory_fraction,
                             vram_gb=a.vram, tiles=a.tiles,
                             camera_model=CameraModel(white_balance=a.white_balance),
                             backend=a.backend, quality=a.quality)
    radiance = renderer.render(camera, a.utc, supersample=a.supersample, scale=a.scale)
    image = renderer.to_srgb(radiance, camera, a.utc)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.output), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if a.hdr:
        np.save(a.hdr, radiance)
    print(a.output)


def cmd_environment(a):
    from .frames import enu_axes, geodetic_to_ecef
    from .render import EarthRenderer, write_hdr

    renderer = EarthRenderer(a.globe, a.patch, memory_fraction=a.memory_fraction,
                             vram_gb=a.vram, backend=a.backend)
    position = geodetic_to_ecef(a.lat, a.lon, 1000.0 * a.altitude_km)
    axes = enu_axes(a.lat, a.lon) if a.axes == "enu" else None
    env = renderer.environment(position, a.utc, axes=axes, width=a.width)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    write_hdr(a.output, env)
    # the units of the map (it scales with k_rgb: a renderer with other units rescales it)
    meta = {"k_rgb": list(renderer.camera_model.k), "lat": a.lat, "lon": a.lon,
            "altitude_km": a.altitude_km, "utc": a.utc, "axes": a.axes, "width": a.width,
            "layout": "orbital_worlds.frames.latlong_directions"}  # fmt: skip
    Path(a.output).with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(a.output)


def cmd_environments(a):
    """The maps of a plan (orbital_worlds.stage.write_environment_plan), beside it; the maps
    already made are kept (it resumes)."""
    import time

    from .render import EarthRenderer, write_hdr

    plan_path = Path(a.plan)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    width = a.width or plan.get("width", 512)
    todo = [m for m in plan["maps"]
            if a.force or not (plan_path.parent / f"{m['name']}.hdr").exists()]  # fmt: skip
    print(f"{len(plan['maps'])} maps in the plan, {len(todo)} to make", flush=True)
    if not todo:
        return
    renderer = EarthRenderer(a.globe, a.patch, memory_fraction=a.memory_fraction,
                             vram_gb=a.vram, backend=a.backend)  # fmt: skip
    t0 = time.time()
    for i, m in enumerate(todo):
        env = renderer.environment(np.asarray(m["position_ecef"]), m["utc"],
                                   axes=np.asarray(m["axes"]), width=width)  # fmt: skip
        out = plan_path.parent / f"{m['name']}.hdr"
        meta = {"k_rgb": list(renderer.camera_model.k), "utc": m["utc"],
                "position_ecef": m["position_ecef"], "axes": m["axes"], "width": width,
                "layout": "orbital_worlds.frames.latlong_directions"}  # fmt: skip
        out.with_suffix(".json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
        write_hdr(out, env)  # last: the .hdr marks the map made
        if i % 10 == 0 or i + 1 == len(todo):
            rate = (time.time() - t0) / (i + 1)
            print(f"{m['name']} ({i + 1}/{len(todo)}, {rate:.2f} s a map, "
                  f"{rate * (len(todo) - i - 1) / 60:.1f} min left)", flush=True)


def cmd_checksums(a):
    from .data import checksums

    if a.action == "write":
        out, n = checksums.write(a.folder, a.manifest, a.workers)
        print(f"{n} files -> {out}")
        return 0
    report = checksums.verify(a.folder, a.manifest, a.workers)
    for kind in ("missing", "changed", "extra"):
        for rel in report[kind]:
            print(f"{kind}: {rel}")
    bad = len(report["missing"]) + len(report["changed"])
    print("OK" if not bad else f"FAILED: {len(report['missing'])} missing, "
          f"{len(report['changed'])} changed", f"({len(report['extra'])} extra)")
    return 1 if bad else 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="orbital-worlds", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def data_args(p, date=True):
        p.add_argument("--data", required=True, help="data root (see orbital_worlds.data.layout)")
        if date:
            p.add_argument("--date", required=True, help="the VIIRS day, YYYY-MM-DD")
            p.add_argument("--satellite", default="NOAA21", choices=("NOAA21", "NOAA20", "SNPP"))
            p.add_argument("--clear-span", nargs=2, metavar=("FIRST", "LAST"),
                           help="days of the clear composite (default: the date's month)")

    p = sub.add_parser("download", help="download inputs (asks before starting)")
    data_args(p, date=False)
    p.add_argument("--date", required=True)
    p.add_argument("--what",
                   default="viirs,bluemarble,water-mask,cloudprops,sea-ice,sea-ice-conc,"
                   "night-lights,clear-days,etopo,tle,winds,aerosol,nbar",
                   help="comma-separated: viirs,bluemarble,water-mask,cloudprops,sea-ice,"
                   "sea-ice-conc,night-lights,clear-days,etopo,tle,winds,aerosol (with --at),"
                   "nbar")  # fmt: skip
    p.add_argument("--satellites", nargs="+", default=["NOAA21", "NOAA20", "SNPP"])
    p.add_argument("--clear-span", nargs=2, metavar=("FIRST", "LAST"))
    p.add_argument("--box", type=float, nargs=4, metavar=("LAT_MIN", "LAT_MAX", "LON_MIN",
                                                          "LON_MAX"), help="default: the globe")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--at", help="UTC instant of the renders: with viirs, also the strip of the "
                   "next or previous day that moves the mosaic's jump of a day to the night side; "
                   "with aerosol, the GEOS-FP mean nearest it")
    p.add_argument("--nbar-px", type=int, nargs="+", default=[600], choices=(300, 600, 1200, 2400),
                   help="MODIS NBAR overviews per sinusoidal tile: 600 (1.85 km, the global "
                   "product), 1200 (926 m, the tiled one), 2400 (463 m, the full resolution)")
    p.add_argument("--yes", action="store_true", help="do not ask")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("clear", help="clear-sky composite of the downloaded days")
    data_args(p, date=False)
    p.add_argument("--date", required=True)
    p.add_argument("--span", nargs=2, metavar=("FIRST", "LAST"))
    p.add_argument("--satellite", default="NOAA21")
    p.add_argument("--quantile", type=float, default=0.25)
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=cmd_clear)

    p = sub.add_parser("terrain", help="decode the ETOPO GeoTIFF")
    data_args(p, date=False)
    p.add_argument("--tif", help="the GeoTIFF (default: under <data>/etopo)")
    p.set_defaults(func=cmd_terrain)

    p = sub.add_parser("globe", help="build the global product")
    data_args(p)
    p.add_argument("--tile-px", type=int, default=96, help="pixels per 512-px tile (96: ~2.6 km)")
    p.add_argument("--no-merge", action="store_true", help="do not merge the seams")
    p.add_argument("--at", help="UTC instant the product is meant for: the day's jump at the "
                   "antimeridian moved to the night side (needs `download --at`), and the "
                   "aerosol of that instant when downloaded (`download --what aerosol --at`)")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_globe)

    p = sub.add_parser("tiles", help="build the tiled product (full resolution, in blocks)")
    data_args(p)
    p.add_argument("--globe", type=Path, required=True,
                   help="the global product it goes with (its fits and wind field)")
    p.add_argument("--at", help="UTC instant the global product was built for (its --at)")
    p.add_argument("--workers", type=int, default=4,
                   help="processes (~7.5 GB of memory each); resumes an interrupted build")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_tiles)

    p = sub.add_parser("patch", help="build a regional patch over a box")
    data_args(p)
    p.add_argument("--box", type=float, nargs=4, required=True,
                   metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"))
    p.add_argument("--tile-px", type=int, default=512)
    p.add_argument("--no-merge", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_patch)

    p = sub.add_parser("scene-patch", help="build the patch of what a list of cameras sees")
    data_args(p)
    p.add_argument("--views", required=True,
                   help='JSON list of {"camera": {...}, "utc": "..."} (see camera_from_dict)')
    p.add_argument("--max-mpx", type=float, default=90.0)
    p.add_argument("--step-px", type=int, default=16)
    p.add_argument("--margin-deg", type=float, default=1.0)
    p.add_argument("--no-merge", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=cmd_scene_patch)

    p = sub.add_parser("render", help="render a view")
    p.add_argument("--globe", required=True)
    p.add_argument("--patch")
    p.add_argument("--tiles", help="a tiled product (instead of a patch): full resolution "
                   "wherever the camera looks")
    p.add_argument("--scale", type=float, default=1.0,
                   help="rays at this fraction of the resolution, resampled up (faster)")
    p.add_argument("--camera", required=True, help="JSON camera (see camera_from_dict)")
    p.add_argument("--utc", required=True)
    p.add_argument("--supersample", type=int, default=1)
    p.add_argument("--white-balance", choices=("daylight", "auto"), default="daylight")
    p.add_argument("--memory-fraction", type=float, default=None)
    p.add_argument("--vram", type=float, default=None,
                   help="GPU memory budget in GB (default: what is free on the device)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--hdr", type=Path, help="also save the linear radiance (.npy)")
    p.add_argument("--backend", choices=("auto", "torch", "warp"), default="auto",
                   help="what renders: warp (the fast GPU kernel, orbital-worlds[fast]) where it "
                   "can run, else torch (auto); or one of them")
    p.add_argument("--quality", choices=("exact", "realtime"), default="exact",
                   help="the warp backend's estimator: exact, or realtime (approximations)")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("environment", help="the light from the Earth at a point (HDR dome)")
    p.add_argument("--globe", required=True)
    p.add_argument("--patch")
    p.add_argument("--lat", type=float, required=True, help="geodetic latitude (deg)")
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--altitude-km", type=float, required=True)
    p.add_argument("--utc", required=True)
    p.add_argument("--axes", choices=("enu", "ecef"), default="enu",
                   help="the map's axes: local East-North-Up there, or ECEF")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--memory-fraction", type=float, default=None)
    p.add_argument("--vram", type=float, default=None,
                   help="GPU memory budget in GB (default: what is free on the device)")
    p.add_argument("--output", type=Path, required=True, help=".hdr file")
    p.add_argument("--backend", choices=("auto", "torch", "warp"), default="auto",
                   help="what renders: warp (the fast GPU kernel, orbital-worlds[fast]) where it "
                   "can run, else torch (auto); or one of them")
    p.set_defaults(func=cmd_environment)

    p = sub.add_parser("environments", help="the earthshine maps of a plan (a run's series)")
    p.add_argument("--plan", required=True, help="plan.json (orbital_worlds.stage)")
    p.add_argument("--globe", required=True)
    p.add_argument("--patch")
    p.add_argument("--width", type=int, default=None, help="default: the plan's")
    p.add_argument("--force", action="store_true", help="make again the maps already made")
    p.add_argument("--memory-fraction", type=float, default=None)
    p.add_argument("--vram", type=float, default=None,
                   help="GPU memory budget in GB (default: what is free on the device)")
    p.add_argument("--backend", choices=("auto", "torch", "warp"), default="auto",
                   help="what renders: warp (the fast GPU kernel, orbital-worlds[fast]) where it "
                   "can run, else torch (auto); or one of them")
    p.set_defaults(func=cmd_environments)

    p = sub.add_parser("moon-download", help="the Moon's sources (LOLA, Kaguya, LROC: ~21 GB)")
    p.add_argument("--raw", required=True)
    p.add_argument("--list", action="store_true", help="print the addresses alone")
    p.set_defaults(func=cmd_moon_download)

    p = sub.add_parser("moon-build", help="the Moon's product from its sources (docs/moon.md)")
    p.add_argument("--raw", required=True, help="the folder of moon-download")
    p.add_argument("--output", required=True, help="the product: serve it with --globe")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=cmd_moon_build)

    p = sub.add_parser("mars-download", help="Mars's sources (HRSC, MOLA, Viking, MARCI: ~18 GB)")
    p.add_argument("--raw", required=True)
    p.add_argument("--list", action="store_true", help="print the addresses alone")
    p.set_defaults(func=cmd_mars_download)

    p = sub.add_parser("mars-build", help="Mars's product from its sources (docs/mars.md)")
    p.add_argument("--raw", required=True, help="the folder of mars-download")
    p.add_argument("--output", required=True, help="the product: serve it with --globe")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--weather", action="store_true",
                   help="only the clouds, frost and dates' dust, for a made product")  # fmt: skip
    p.set_defaults(func=cmd_mars_build)

    p = sub.add_parser("serve", help="the Earth's light and the Earth on request (JSON lines)")
    p.add_argument("--globe", required=True)
    p.add_argument("--patch")
    p.add_argument("--tiles")
    p.add_argument("--vram", type=float, default=None, help="GPU memory budget in GB")
    p.add_argument("--backend", choices=("auto", "torch", "warp"), default="auto",
                   help="what renders: warp (the fast GPU kernel, orbital-worlds[fast]) where it "
                   "can run, else torch (auto); or one of them")
    p.add_argument("--quality", choices=("exact", "realtime"), default="exact",
                   help="the warp backend's estimator: exact, or realtime (approximations)")
    p.add_argument("--tiled-px", type=int, default=None,
                   help="the side (texels) of the full-resolution patch assembled from --tiles "
                   "(default: the largest of 4096, 3072, 2048, 1024 that fits --vram; 7168: "
                   "31.5 deg, the whole Earth a camera in low orbit sees, with --vram 13)")
    p.add_argument("--handover", choices=("prefetch", "single"), default="prefetch",
                   help="how a view leaving the patch assembled from --tiles gets the next one: "
                   "assembled meanwhile in a thread, two patches held then, the one given up let "
                   "go (prefetch), or one patch at a time, its margin drawn as long as it holds "
                   "the view and the next assembled in the frame that needs it (single, for when "
                   "the card's memory falls short: about 3 GB less at the peak at 7168 px for a "
                   "pause of the assembly's time at each change, 1.7-2.0 s)")
    p.add_argument("--reuse", choices=("none", "world"), default="none",
                   help="the Earth's samples reused from frame to frame (warp backend): none, "
                   "or world: one ray for two pixels on a lattice anchored to the ground, "
                   "resolved from the last 32 frames, and each frame's own rays at the "
                   "Earth's edge and on the ground just uncovered, in place of the requests' "
                   "supersampling (orbital_worlds.fast.reuse)")
    p.add_argument("--reanchor", choices=("spread", "whole"), default="spread",
                   help="--reuse world: its samples started afresh after a cut 2 of their 32 "
                   "classes a frame into a second ring, production's render meanwhile "
                   "(spread), or the 32 in the frame after it, one ring (whole: a frame of "
                   "~0.25 s then at 1920 x 1080; the examples' --preset production)")
    p.add_argument("--sky-earth", help="under the Moon: the global product of the Earth in its sky")
    p.set_defaults(func=lambda a: __import__("orbital_worlds.server", fromlist=["serve"]).serve(
        a.globe, a.patch, a.tiles, a.vram, a.backend, a.quality, a.tiled_px, a.handover,
        a.reuse, a.reanchor, **({"sky_earth": a.sky_earth} if a.sky_earth else {})))

    p = sub.add_parser("checksums", help="write or verify a folder's SHA-256 manifest")
    p.add_argument("action", choices=("write", "verify"))
    p.add_argument("folder", help="a data root (--data), a product or any folder")
    p.add_argument("--manifest", help="the manifest's path (default: <folder>/SHA256SUMS)")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=cmd_checksums)

    a = parser.parse_args(argv)
    code = a.func(a)
    return code if isinstance(code, int) and not isinstance(code, bool) else None


if __name__ == "__main__":
    sys.exit(main())
