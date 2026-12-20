"""Where the downloaded inputs live under a data root, and the inputs of one VIIRS day.

    <root>/gibs/<layer>/<date>/<level>/<row>_<col>.<ext>   GIBS tiles (download.gibs)
    <root>/gibs/colormaps/<name>.xml                       colormaps of the cloud retrievals
    <root>/clear/<layer>/<first>_<last>/                   clear-sky composites (data.clear)
    <root>/etopo/etopo2022-30s-surface.npy                 relief (data.terrain)
    <root>/etopo/etopo2022-30s-ocean.npy                   its ocean (data.terrain)
    <root>/tle/<SATELLITE>.txt                             two-line elements (data.celestrak)
    <root>/mcd43a4/<date>/<px>/                            MODIS NBAR of the day (data.nbar)
"""

import calendar
from dataclasses import dataclass
from datetime import date as Date
from pathlib import Path

from . import gibs
from .terrain import FILE as TERRAIN_FILE


def month_span(day):
    """(first, last) days of the calendar month of `day` (ISO strings): the default span of
    the clear-sky composite."""
    d = Date.fromisoformat(day)
    return (d.replace(day=1).isoformat(),
            d.replace(day=calendar.monthrange(d.year, d.month)[1]).isoformat())  # fmt: skip


@dataclass
class Inputs:
    """The builder's inputs for the VIIRS `day` under `root` (None where absent)."""

    root: Path
    day: str
    satellite: str = "NOAA21"
    clear_span: tuple | None = None

    def __post_init__(self):
        self.root = Path(self.root).expanduser()
        if self.clear_span is None:
            self.clear_span = month_span(self.day)

    def _existing(self, path):
        return path if path.exists() else None

    def tiles(self, satellite=None, day=None):
        layer = gibs.true_colour(satellite or self.satellite)
        return self.root / "gibs" / layer / (day or self.day) / str(gibs.LEVEL)

    @property
    def blue_marble(self):
        return self._existing(self.root / "gibs" / gibs.BLUE_MARBLE / "static" / str(gibs.LEVEL))

    @property
    def water_mask(self):
        """GIBS's water mask tiles (data.gibs.WATER_MASK at WATER_MASK_LEVEL), or None."""
        return self._existing(self.root / "gibs" / gibs.WATER_MASK / "static"
                              / str(gibs.WATER_MASK_LEVEL))  # fmt: skip

    @property
    def clear(self):
        layer = gibs.true_colour(self.satellite)
        first, last = self.clear_span
        return self._existing(self.root / "clear" / layer / f"{first}_{last}")

    @property
    def terrain(self):
        return self._existing(self.root / "etopo" / TERRAIN_FILE)

    @property
    def cloud_props(self):
        """The GIBS root if it holds both cloud retrievals of the day and their colormaps."""
        g = self.root / "gibs"
        need = [g / gibs.CLOUD_TOP / self.day / "6", g / gibs.CLOUD_COT / self.day / "6"]
        need += [g / "colormaps" / f"{n}.xml" for n in gibs.COLORMAPS.values()]
        return g if all(p.exists() for p in need) else None

    @property
    def sea_ice(self):
        """The day's MODIS sea-ice extent tiles, or None."""
        return self._existing(self.root / "gibs" / gibs.SEA_ICE / self.day
                              / str(gibs.SEA_ICE_LEVEL))  # fmt: skip

    @property
    def sea_ice_conc(self):
        """The day's OSI SAF sea-ice concentration files (data.seaice), or None."""
        from .seaice import files

        return files(self.root, self.day) or None

    @property
    def nbar(self):
        """{px: folder} of the day's MODIS NBAR downloaded (data.nbar), or None."""
        from .nbar import downloaded

        return downloaded(self.root, self.day) or None

    @property
    def winds(self):
        """The day's prepared GFS winds (data.winds), or None."""
        return self._existing(self.root / "gfs" / f"winds-{self.day}.npz")

    def tle(self, satellite):
        return self._existing(self.root / "tle" / f"{satellite}.txt")

    def strip(self, when):
        """The strip of another day's mosaics for a render at `when` (`seams.day_seam`), as
        build_patch takes it, or None (also, with a warning, when its tiles are not
        downloaded)."""
        from ..frames import as_utc
        from .seams import day_seam

        seam = day_seam(self.day, as_utc(when))
        if seam is None:
            return None
        other, lon, side = seam
        others = [s for s in gibs.SATELLITES if s != self.satellite]
        main = self.tiles(day=other)
        if not main.exists():  # the day's jump stays at the antimeridian
            print(f"warning: no tiles of {other} at {main}: the day's jump stays at the "
                  f"antimeridian (download them with `download --what viirs --date {self.day} "
                  f"--at {when}`)")
            return None
        merged = [self.tiles(s, day=other) for s in others]
        return main, lon, side, other, merged

    def merge(self):
        """(tle of the main satellite, other satellites' tiles, their tles) when all exist."""
        others = [s for s in gibs.SATELLITES if s != self.satellite]
        tiles = [self.tiles(s) for s in others]
        tles = [self.tle(s) for s in [self.satellite, *others]]
        if all(t.exists() for t in tiles) and all(tles):
            return tles[0], tiles, tles[1:]
        return None, [], []
