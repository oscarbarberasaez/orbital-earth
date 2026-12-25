"""The aerosol optical depth of the day from NASA GMAO's GEOS-FP, for the renderer's air.

The renderer's aerosol (atmosphere.Atmosphere) is one vertical profile of optical depth tau0
(~0.13 at 550 nm); with the day's map each ray's profile is scaled by tau(lat, lon) / tau0, read
where the ray meets the ground (or at its closest approach). Source: the GEOS-FP assimilation's
3-hourly means of the aerosol diagnostics (collection tavg3_2d_aer_Nx, 0.25 x 0.3125 deg; NASA
GMAO, the GEOS-5 Forward Processing system), served without an account by NCCS's OPeNDAP
server, which serves the assimilation as one aggregate (its time axis, read from the DAS,
started on 2017-12-01 on 2026-12-19; the docstring said 2026-02-27 before, read from a shorter
aggregate on 2026-12-18). Of it, at the mean nearest the instant: TOTEXTTAU, the total aerosol
optical depth at 550 nm, and TOTANGSTR, its Angstrom exponent (470-870 nm; stored, not yet used
by the renderer), as the server's attributes name them; and the species' optical depths at
550 nm, of which the share of the continental ones (sulfate SUEXTTAU, organic and black carbon
OCEXTTAU and BCEXTTAU, nitrate NIEXTTAU, brown carbon BREXTTAU) against those with sea salt
(SSEXTTAU) and dust (DUEXTTAU), which mixes OPAC's continental average into the renderer's
maritime phase. The continental species are those the aggregate serves (its DAS): on
2026-12-19 it no longer served BREXTTAU, and the share is taken without it (the file's
`species` lists those used); the two totals, sea salt, dust and at least one continental
species are required. Eight or nine 3 MB requests (only those fields, at that time: OPeNDAP's
constraint), in its binary encoding (DAP2: XDR, big-endian float32).

    <root>/geosfp/aer-<YYYYMMDD_HHMM>.npz   aod550, angstrom and continental (the share) on
                                            GEOS-FP's own grid (data root)
    <product>/aerosol.npy                   (3, 720, 1152) float16: aod550, the Angstrom
                                            exponent and the continental share, cell-centred,
                                            rows from the north, columns from 180 W
"""

import json
import re
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

BASE = "https://opendap.nccs.nasa.gov/dods/GEOS-5/fp/0.25_deg/assim/tavg3_2d_aer_Nx"
ATTRIBUTION = "NASA GMAO GEOS-FP, tavg3_2d_aer_Nx (NCCS OPeNDAP)"
FIELDS = {"aod550": "totexttau", "angstrom": "totangstr"}
# the species' optical depths at 550 nm: the continental ones and the rest (sea salt, dust)
CONTINENTAL = ("suexttau", "ocexttau", "bcexttau", "niexttau", "brexttau")
MARINE_DUST = ("ssexttau", "duexttau")
FILL = 1.0e15
AGENT = "orbital-worlds/0.1"
NLAT, NLON = 721, 1152  # GEOS-FP's nodes: -90 .. 90 every 0.25 deg, -180 every 0.3125 deg


def folder(root):
    return Path(root) / "geosfp"


def _get(url, timeout=120):
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as r:
        return r.read()


def time_axis(das_text):
    """(first mean's centre as a UTC datetime, step, count) of the aggregate's time axis from
    its DAS (GrADS attributes grads_min "01:30z01dec2017", grads_step "180mn", grads_size)."""
    block = das_text[das_text.index("    time {"):]
    block = block[: block.index("}")]

    def attr(name):
        return re.search(rf'{name} "([^"]+)"', block).group(1)

    first = datetime.strptime(attr("grads_min"), "%H:%Mz%d%b%Y").replace(tzinfo=timezone.utc)
    step = attr("grads_step")
    if not step.endswith("mn"):
        raise ValueError(f"unexpected time step {step!r}")
    return first, timedelta(minutes=int(step[:-2])), int(attr("grads_size"))


def variables(das_text):
    """The names of the variables a DAS lists (its blocks of attributes, one per variable,
    indented by four spaces)."""
    return set(re.findall(r"^    (\w+) \{", das_text, flags=re.MULTILINE))


def served_species(das_text):
    """(continental species, sea salt and dust) the aggregate serves, from its DAS: the
    totals, sea salt and dust must be there and at least one continental species."""
    names = variables(das_text)
    missing = [n for n in (*FIELDS.values(), *MARINE_DUST) if n not in names]
    cont = tuple(n for n in CONTINENTAL if n in names)
    if missing or not cont:
        raise ValueError(f"GEOS-FP's aggregate does not serve {missing or list(CONTINENTAL)}")
    return cont, MARINE_DUST


def nearest_index(at, first, step, count):
    """The index of the 3-hourly mean whose centre is nearest `at`, and that centre."""
    i = round((at - first) / step)
    if not 0 <= i < count:
        last = first + (count - 1) * step
        raise ValueError(f"{at} is outside GEOS-FP's OPeNDAP aggregate ({first} .. {last})")
    return i, first + i * step


def parse_dods(data, shape):
    """The float32 array of a DAP2 binary response holding one array (`shape`)."""
    k = data.index(b"\nData:\n") + len(b"\nData:\n")
    n = int(np.prod(shape))
    counts = np.frombuffer(data[k : k + 8], dtype=">u4")
    if counts[0] != n or counts[1] != n:
        raise ValueError(f"expected {n} values, the response holds {counts.tolist()}")
    return np.frombuffer(data[k + 8 : k + 8 + 4 * n], dtype=">f4").astype(np.float32).reshape(
        shape)


def fetch_field(name, index):
    """One field (NLAT, NLON) of the aggregate at a time index (rows from the south)."""
    url = f"{BASE}.dods?{name}.{name}[{index}:{index}][0:{NLAT - 1}][0:{NLON - 1}]"
    return parse_dods(_get(url), (1, NLAT, NLON))[0]


def download(root, at):
    """Fetch the mean nearest the UTC instant `at` into <root>/geosfp/aer-<stamp>.npz (aod550,
    angstrom and the continental share on GEOS-FP's nodes, its centre `utc`); returns {file:
    bytes or "kept"}. A file of before the share is fetched again."""
    from ..frames import as_utc

    das = _get(BASE + ".das").decode()
    first, step, count = time_axis(das)
    index, centre = nearest_index(as_utc(at), first, step, count)
    path = folder(root) / f"aer-{centre:%Y%m%d_%H%M}.npz"
    if path.exists():
        with np.load(path) as z:
            if "continental" in z.files:
                return {path.name: "kept"}
    cont, rest = served_species(das)
    fields = {key: fetch_field(name, index) for key, name in FIELDS.items()}
    species = {name: fetch_field(name, index) for name in cont + rest}
    for key, values in {**fields, **species}.items():
        if not np.isfinite(values).all() or (values >= 0.5 * FILL).any():
            raise ValueError(f"GEOS-FP {key} at {centre} has missing values")
    fields["continental"] = continental_share(species, cont)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, utc=str(centre), source=BASE, species=np.array(cont + rest),
                        **fields)  # fmt: skip
    return {path.name: path.stat().st_size}


def continental_share(species, continental=CONTINENTAL):
    """The continental species' share of the speciated optical depth (0 where there is none);
    `continental`: those of them to count (the ones served)."""
    cont = sum(np.maximum(species[n], 0.0) for n in continental)
    rest = sum(np.maximum(species[n], 0.0) for n in MARINE_DUST)
    total = cont + rest
    return np.where(total > 0, cont / np.maximum(total, 1e-12), 0.0).astype(np.float32)


def downloaded(root, at):
    """The file of the mean nearest `at` (3-hourly, centred at 01:30, 04:30, ... UTC), or
    None when not downloaded."""
    from ..frames import as_utc

    at = as_utc(at)
    day = at.replace(hour=0, minute=0, second=0, microsecond=0)
    k = round((at - day - timedelta(minutes=90)) / timedelta(hours=3))
    centre = day + timedelta(minutes=90) + k * timedelta(hours=3)
    path = folder(root) / f"aer-{centre:%Y%m%d_%H%M}.npz"
    return path if path.exists() else None


def to_cells(nodes):
    """GEOS-FP's node grid (NLAT, NLON; rows from the south, columns from 180 W) as the
    renderer's cell-centred one (NLAT - 1, NLON; rows from the north, columns from 180 W: see
    _core.grid_bilinear): each cell the mean of its corner nodes (the centres lie half a node
    step from them in both directions)."""
    rows = 0.5 * (nodes[1:] + nodes[:-1])
    cells = 0.5 * (rows + np.roll(rows, -1, axis=1))
    return cells[::-1].copy()


def add_aerosol(output, path):
    """Write <output>/aerosol.npy, the day's aerosol (aod550, Angstrom exponent and, when the
    file has it, the continental share, float16, (3, 720, 1152)) from a downloaded mean
    (`download`), and note it in globe.json."""
    output = Path(output)
    with np.load(path) as z:
        maps = [to_cells(z["aod550"]), to_cells(z["angstrom"])]
        if "continental" in z.files:
            maps.append(to_cells(z["continental"]))
        cells = np.stack(maps)
        utc = str(z["utc"])
    np.save(output / "aerosol.npy", cells.astype(np.float16))
    lat = np.deg2rad(np.linspace(90 - 0.125, -90 + 0.125, cells.shape[1]))
    weight = np.cos(lat)[:, None] * np.ones_like(cells[0])
    meta = json.loads((output / "globe.json").read_text(encoding="utf-8"))
    meta["aerosol"] = {"source": ATTRIBUTION, "utc": utc, "file": Path(path).name,
                       "aod550_mean": round(float((cells[0] * weight).sum() / weight.sum()), 4),
                       "aod550_median": round(float(np.median(cells[0])), 4)}  # fmt: skip
    if len(cells) > 2:  # the continental share, weighted by area and optical depth
        w = weight * cells[0]
        meta["aerosol"]["continental_share_mean"] = round(float((cells[2] * w).sum() / w.sum()),
                                                          4)  # fmt: skip
    (output / "globe.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return output / "aerosol.npy"


__all__ = ["add_aerosol", "continental_share", "download", "downloaded", "fetch_field",
           "served_species", "to_cells"]
