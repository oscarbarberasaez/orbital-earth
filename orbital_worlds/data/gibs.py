"""NASA GIBS tiles: VIIRS true colour, Blue Marble and cloud retrievals.

Tiles of the WMTS EPSG:4326 service ("250m" tile matrix set for the imagery, "1km" for the
retrievals, "500m" for the static Blue Marble; 512 px, 288 / 2^level degrees each: level 7 is
~490 m, level 6 of the "1km" set ~1 km) are saved as
<root>/<layer>/<date>/<level>/<row>_<col>.<ext>; existing files are skipped (resumable). Boxes
may cross the antimeridian (longitudes above 180 wrap). A manifest.json in <root> records what
was downloaded.

Imagery and retrievals: NASA EOSDIS Global Imagery Browse Services (GIBS), free and open data.
GIBS asks for the acknowledgement "We acknowledge the use of imagery provided by services from
NASA's Global Imagery Browse Services (GIBS), part of NASA's Earth Science Data and Information
System (ESDIS)." (and, for the Blue Marble, credit NASA Earth Observatory).
"""

import json
import math
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = ("https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/{layer}/default/{date}/{matrix}/"
       "{level}/{row}/{col}.{ext}")  # fmt: skip
STATIC_URL = ("https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/{layer}/default/{matrix}/"
              "{level}/{row}/{col}.{served}")  # fmt: skip
COLORMAP_URL = "https://gibs.earthdata.nasa.gov/colormaps/v1.3/{name}.xml"
AGENT = "orbital-worlds/0.1"
ATTRIBUTION = "NASA EOSDIS Global Imagery Browse Services (GIBS)"
LEVEL = 7  # the imagery level used by the builders: 2.25 deg per 512-px tile, ~490 m
SATELLITES = ("NOAA21", "NOAA20", "SNPP")
BLUE_MARBLE = "BlueMarble_NextGeneration"
CLOUD_TOP = "VIIRS_NOAA20_Cloud_Top_Height_Day"
CLOUD_COT = "VIIRS_NOAA20_Cloud_Optical_Thickness"
# daily sea-ice extent of MODIS on Terra (GIBS's daily layer of the MOD29 L2 swaths,
# doi:10.5067/MODIS/MOD29.061; "1km" set, PNG): one colour where the clear-sky
# daytime pass saw sea ice, transparent elsewhere (open water, clouds, land, night)
SEA_ICE = "MODIS_Terra_Sea_Ice"
SEA_ICE_LEVEL = 4  # 18 deg per 512-px tile, ~4 km
# city lights: the NASA Black Marble 2016 annual composite (VIIRS day/night band), "500m" set
NIGHT_LIGHTS = "VIIRS_Black_Marble"
NIGHT_LIGHTS_DATE = "2016-01-01"
NIGHT_LIGHTS_LEVEL = 5  # 9 deg per tile, ~2 km
# water: GIBS's static "Water Mask (MODIS/SRTM)" ("250m" set, PNG with a palette: 1 water, 0
# not), level 8 (1.125 deg per 512-px tile, ~245 m): lakes the Blue Marble's colour misses
WATER_MASK = "MODIS_Water_Mask"
WATER_MASK_LEVEL = 8
COLORMAPS = {CLOUD_TOP: "MODIS_VIIRS_Cloud_Top_Height",
             CLOUD_COT: "MODIS_VIIRS_Cloud_Optical_Thickness"}  # fmt: skip


def true_colour(satellite):
    """GIBS layer of a VIIRS satellite's Corrected Reflectance true colour."""
    return f"VIIRS_{satellite}_CorrectedReflectance_TrueColor"


def tiles(box, level):
    """Tiles (row, col) of `level` covering box (lat_min, lat_max, lon_min, lon_max) and the
    tile size in degrees."""
    span = 288.0 / 2**level
    cols_total, rows_total = round(360 / span), round(180 / span)
    rows = range(max(0, math.floor((90 - box[1]) / span)),
                 min(rows_total - 1, math.floor((90 - box[0]) / span)) + 1)  # fmt: skip
    first, last = math.floor((box[2] + 180) / span), math.floor((box[3] + 180) / span)
    cols = sorted({c % cols_total for c in range(first, last + 1)})
    return [(r, c) for r in rows for c in cols], span


def fetch(url, path, retries=4):
    """Download `url` to `path` unless it exists; (status, bytes)."""
    path = Path(path)
    if path.exists():
        return "kept", path.stat().st_size
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            return "new", len(data)
        except urllib.error.HTTPError as error:
            if error.code == 404:  # no tile there (no data that day): not retried
                return "missing", 0
            if attempt == retries - 1:
                return f"failed: {error}", 0
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == retries - 1:
                return f"failed: {error}", 0
        time.sleep(2 * (attempt + 1))
    return "failed", 0


def download(root, layer, date, box, level=LEVEL, matrix="250m", ext="jpg", workers=4):
    """Download the tiles of `layer` on `date` ("static" for layers without time) over `box`;
    returns the manifest entry."""
    todo, span = tiles(box, level)
    folder = Path(root) / layer / date / str(level)
    folder.mkdir(parents=True, exist_ok=True)
    url = STATIC_URL if date == "static" else URL
    # a static JPEG layer is served as .jpeg and stored as .jpg like the dated imagery
    served = "jpeg" if ext == "jpg" else ext
    jobs = [(url.format(layer=layer, date=date, level=level, row=r, col=c, matrix=matrix,
                        ext=ext, served=served), folder / f"{r}_{c}.{ext}")
            for r, c in todo]  # fmt: skip
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda job: fetch(*job), jobs))
    failed = [str(p) for (_, p), (s, _) in zip(jobs, results, strict=True) if s.startswith("f")]
    entry = {"url": url, "layer": layer, "date": date, "level": level, "tile_deg": span,
             "box": list(box), "tiles": len(todo), "bytes": sum(n for _, n in results),
             "new": sum(s == "new" for s, _ in results),
             "missing": sum(s == "missing" for s, _ in results), "failed": failed,
             "attribution": ATTRIBUTION}  # fmt: skip
    manifest_path = Path(root) / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[f"{layer}/{date}/{level}"] = entry
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    return entry


def download_colormaps(root):
    """The colormap XML of each cloud retrieval layer into <root>/colormaps."""
    folder = Path(root) / "colormaps"
    folder.mkdir(parents=True, exist_ok=True)
    return {name: fetch(COLORMAP_URL.format(name=name), folder / f"{name}.xml")[0]
            for name in COLORMAPS.values()}  # fmt: skip


def estimate(box, level=LEVEL, kb_per_tile=36.0):
    """(tiles, approximate MB) of one layer and date over `box` (a level-7 true-colour tile is
    ~36 kB on average; a whole day ~460 MB)."""
    todo, _ = tiles(box, level)
    return len(todo), len(todo) * kb_per_tile / 1e3
