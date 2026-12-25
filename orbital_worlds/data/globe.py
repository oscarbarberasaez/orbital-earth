"""The global product: the patch builder over the whole globe at reduced resolution.

Each 512-px tile of GIBS level 7 is read at `tile_px` pixels (default 96: 2.25 deg / 96 =
0.0234 deg, ~2.6 km at the equator; 15360 x 7680 texels). The clouds' own reflectance and the
clear surface come out exactly as in a regional patch, so a patch and the global layer around it
match. The global layer needs no cloud-retrieval maps nor terrain (only the patches shade the
relief); the cloud retrieval still keeps whole grey decks from being taken for sun glint, and the
relief tells inland water from the sea. Seams between the day's passes are merged from the other
VIIRS when their tiles and elements are present.

Writes surface.png, own.png and globe.json in `output` (and, built for an instant with the
day's winds, the cloud tops moved by the wind and wind10.npy, the surface wind of the sun
glint; with the aerosol of that instant downloaded, aerosol.npy, its optical depth:
data.aerosol). CPU only: ~10 min and ~40 GB of RAM for 15360 x 7680 texels.
"""

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .layout import Inputs
from .patch import build_patch

GLOBE_BOX = (-90.0, 90.0, -180.0, 179.999)  # the last tile column ends at 180 deg


def add_surface_wind(output, winds_path, at):
    """Write <output>/wind10.npy, the wind speed 10 m above the ground (m/s, 1-degree cells,
    rows from the north, columns from 180 W) at the UTC instant `at`, from the day's prepared
    GFS winds (data.winds), and note it in globe.json; the renderer's sun glint reads it.
    Returns the file, or None when the winds lack the surface wind (prepared before it was
    downloaded)."""
    from ..frames import as_utc
    from .winds import Winds

    output = Path(output)
    winds = Winds(winds_path)
    start = datetime.fromisoformat(winds.day).replace(tzinfo=timezone.utc)
    speed = winds.surface_speed((as_utc(at) - start).total_seconds())
    if speed is None:
        return None
    path = output / "wind10.npy"
    np.save(path, speed.astype(np.float16))
    meta = json.loads((output / "globe.json").read_text())
    meta["surface_wind"] = {"source": "GFS 10 m wind", "utc": str(as_utc(at)),
                            "median_m_s": round(float(np.median(speed)), 2)}  # fmt: skip
    (output / "globe.json").write_text(json.dumps(meta, indent=1) + "\n")
    return path


def build_globe(inputs, output, tile_px=96, merge=True, at=None, advect=True, **options):
    """Build the global product of `inputs` (layout.Inputs) into `output`. `at`: the UTC
    instant it is meant to be rendered at: the mosaic's jump of a day (at the antimeridian) is
    moved to where it is night then, with a strip of the next or the previous day
    (`seams.day_seam`; its tiles downloaded), and, with the day's winds (data.winds) and
    `advect`, the clouds are moved by the wind from their passes to it (data.advect)."""
    output = Path(output)
    if inputs.blue_marble is None:
        raise SystemExit(f"no Blue Marble tiles under {inputs.root} (download them first)")
    tiles = inputs.tiles()
    if not tiles.exists():
        raise SystemExit(f"no VIIRS tiles at {tiles}")
    tle, merge_tiles, merge_tles = inputs.merge() if merge else (None, [], [])
    strip = inputs.strip(at) if at is not None else None
    if strip is not None and not merge:
        strip = strip[:4]
    started = time.time()
    work = output / "build"
    meta = build_patch(tiles, GLOBE_BOX, work, inputs.blue_marble, clear_composite=inputs.clear,
                       terrain=inputs.terrain, cloud_props=inputs.cloud_props,
                       cloud_props_date=inputs.day, tle=tle, merge_tiles=merge_tiles,
                       merge_tles=merge_tles, day=inputs.day, extras=False, tile_px=tile_px,
                       sea_ice_tiles=inputs.sea_ice, sea_ice_conc=inputs.sea_ice_conc,
                       strip=strip, nbar=inputs.nbar, water_tiles=inputs.water_mask,
                       **options)  # fmt: skip
    for name in ("surface.png", "fractions.png", "own.png", "tops.npy", "thick.npy", "fits.npz"):
        if (work / name).exists():
            shutil.move(str(work / name), str(output / name))
    from .lights import add_lights

    meta["night_lights"] = add_lights(output, inputs.root)  # Black Marble, when downloaded
    meta["product"] = "global layer of orbital_worlds"
    meta["meant_for_utc"] = None if at is None else str(at)
    meta["seconds"] = time.time() - started
    (output / "globe.json").write_text(json.dumps(meta, indent=1) + "\n")
    shutil.rmtree(work)
    if at is not None and inputs.winds is not None:
        add_surface_wind(output, inputs.winds, at)  # the sea's roughness at `at`
    if at is not None:  # the aerosol's optical depth at `at` (data.aerosol), when downloaded
        from .aerosol import add_aerosol, downloaded

        found = downloaded(inputs.root, at)
        if found is None:
            print("no GEOS-FP aerosol for", at, "(download --what aerosol --at): the renderer's "
                  "profile everywhere")
        else:
            add_aerosol(output, found)
    if (at is not None and advect and inputs.winds is not None and tle is not None
            and (output / "tops.npy").exists()):  # fmt: skip
        # the clouds moved by the wind from their passes to `at` (data.advect)
        from ..frames import as_utc
        from .advect import advect_product

        seam = None if strip is None else (strip[1], strip[2], strip[3])
        advect_product(output, inputs.winds, as_utc(at), tle, inputs.day, seam)
        meta = json.loads((output / "globe.json").read_text())
        meta["seconds"] = time.time() - started
        (output / "globe.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


__all__ = ["Inputs", "add_surface_wind", "build_globe"]
