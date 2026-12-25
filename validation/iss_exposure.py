"""The camera in manual mode (E = L t S / N^2 of the rendered luminance) against NASA's ISS
photographs of 2026-09-22, the day of the data.

The 37 photographs ISS075-E-150509 to 150545 (Nikon Z 9, 50-290 mm, 1/640 s, f/14-22,
ISO 500-640; NASA's 640 px catalogue JPEGs), each with its catalogue page (time, ISS nadir
and altitude, the photo centre estimated by machine learning) and the EXIF of the original
(its first 128 kB). examples/validate_iss.py finds each camera's pose by matching the photo
to an environment map rendered from the ISS and renders the view with the photo's own
settings: the Tibesti, the Sahara and the Nile (150509-150529) on a map of 4096 columns over
the whole sky; the Levant (150530-150545, 78-290 mm) on 8192, around the direction to the
catalogue's centre where it gives one. examples/validate_iss_report.py fits one camera
response to all (blocks of 16 px), leaving out the two 95 mm photographs whose poses failed
(150526, 150527), and evaluates each scene on a response fitted to the others.

Claim (docs/model.md, "Validation against ISS photographs"; README, "Exposure"): 35 photographs,
the settings span 1.66 stops; one response for all (gamma 0.83) leaves the photos' offsets a
standard deviation of 0.13 stops, each scene held out 0.19; the fitted 18 % grey 0.9 stop below
the standard output sensitivity's (CIPA DC-004, after ISO 12232). Measured on 2026-12-21 on
2.0.0's product built at 11:17 (gamma 0.83, 18 % grey -0.933 stop, the spreads 0.127 / 0.19),
with the poses kept in validation/iss_poses.json (`--search-poses` finds them again: on the
Levant's hazy frames the search is fragile, correlation 0.07-0.15, and on v11 it lands up to 8.5
deg away, which widens the spreads to 0.149 / 0.227). On 2026-12-19, on a product built before
2.0.0's last changes to the water and the camera, gamma was 0.882, the grey -0.912 stop and the
spreads 0.128 / 0.187: the slope moves with the render's contrast, the spreads do not. The
figures before (gamma 0.74, 0.17 / 0.24 stops, 1.0 stop) were measured on a product of
2026-12-17 that no longer exists.

Needs a CUDA GPU (~5 GB free) and a global product of the day (`--globe`; the docs' run used
one built `--at` 11:17 UTC, the photos' time); downloads 37 x ~0.2 MB into
validation/cache/iss; ~20-30 min on an RTX 5080.

    python validation/iss_exposure.py --globe <global product of 2026-09-22>
"""

import argparse
import html
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from _common import CACHE, HERE, report

EOL = "https://eol.jsc.nasa.gov"
FRAMES = range(150509, 150546)
LEVANT = 150530  # the first frame of the Levant
EXCLUDED = ("ISS075-E-150526", "ISS075-E-150527")  # the 95 mm pair whose poses failed
# The cameras' poses, found once (examples/validate_iss.py, product of e1ab09b) and kept: the
# validation measures the exposure, and the search is fragile on the Levant's hazy frames
# (correlation 0.07-0.15), where a changed product can move it by up to 8.5 deg.
POSES = HERE / "iss_poses.json"
EXIF_TAGS = ("ExposureTime", "FNumber", "ISOSpeedRatings", "PhotographicSensitivity",
             "FocalLength", "Model", "ExposureBiasValue", "ExposureProgram", "MeteringMode",
             "DateTimeOriginal", "LensModel", "FocalPlaneXResolution")  # fmt: skip
EXAMPLES = HERE.parent / "examples"
NEEDED = {"ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength"}
SUMMARY = ("photos", "exposure_range_stops", "offset_spread_stops_sd", "offset_range_stops",
           "held_out_spread_stops_sd", "fit_gamma", "land_fit_gamma", "fit_e18",
           "fit_vs_iso_stops", "rendered_luminance_range_stops",
           "sea_minus_land_stops")  # fmt: skip


def _get(url, byte_range=None):
    headers = {"User-Agent": "orbital-worlds/0.1"}
    if byte_range:
        headers["Range"] = byte_range
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        return r.read()


def _degrees(text, label):
    """(lat, lon) after `label` in a catalogue page's text ("12.3° N, 45.6° E"), or None."""
    m = re.search(label + r"\s*([0-9.]+)\W{0,3}\s*([NS]),\s*([0-9.]+)\W{0,3}\s*([EW])", text)
    if not m:
        return None
    lat = float(m.group(1)) * (1 if m.group(2) == "N" else -1)
    return [lat, float(m.group(3)) * (1 if m.group(4) == "E" else -1)]


def photo(folder, frame):
    """The 640 px JPEG of one photograph into `folder`, and its metadata: from its catalogue
    page (date, time, ISS nadir, altitude, focal length, camera, the machine-learning centre)
    and the EXIF of the original."""
    from PIL import ExifTags, Image

    pid = f"ISS075-E-{frame}"
    page = _get(f"{EOL}/SearchPhotos/photo.pl?mission=ISS075&roll=E&frame={frame}")
    text = re.sub(r"<[^>]+>", " ", page.decode("utf-8", "replace"))
    text = re.sub(r"\s+", " ", html.unescape(text))
    t = re.search(r"Time taken\s*([0-9:]+) GMT", text)
    d = re.search(r"Date taken\s*([0-9.]+)", text)
    alt = re.search(r"\((\d+)km\)", text)
    focal = re.search(r"Focal Length:?\s*(\d+)mm", text)
    camera = re.search(r"Camera:\s*([A-Z0-9 ]+?) S/N", text)
    small = _get(f"{EOL}/DatabaseImages/ESC/small/ISS075/{pid}.JPG")
    (folder / f"{pid}.jpg").write_bytes(small)
    head = _get(f"{EOL}/DatabaseImages/ESC/large/ISS075/{pid}.JPG", "bytes=0-131071")
    exif = {}
    ex = Image.open(io.BytesIO(head)).getexif()
    for k, v in list(ex.items()) + list(ex.get_ifd(0x8769).items()):
        name = ExifTags.TAGS.get(k, str(k))
        if name in EXIF_TAGS:
            exif[name] = float(v) if hasattr(v, "numerator") else (
                v if isinstance(v, int | str) else str(v))  # fmt: skip
    if "ISOSpeedRatings" not in exif and "PhotographicSensitivity" in exif:
        exif["ISOSpeedRatings"] = exif["PhotographicSensitivity"]
    return pid, {"date": d.group(1) if d else None, "time": t.group(1) if t else None,
                 "nadir": _degrees(text, "Spacecraft nadir point:"),
                 "alt_km": int(alt.group(1)) if alt else None,
                 "focal_mm": int(focal.group(1)) if focal else None,
                 "camera": camera.group(1).strip() if camera else None,
                 "ml_centre": _degrees(text, "machine learning:"), "exif": exif}  # fmt: skip


def download(folder):
    """The photographs and photos.json in `folder` (kept when there)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "photos.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for frame in FRAMES:
        pid = f"ISS075-E-{frame}"
        if pid in meta and (folder / f"{pid}.jpg").exists():
            continue
        pid, meta[pid] = photo(folder, frame)
        m = meta[pid]
        if None in (m["date"], m["time"], m["nadir"], m["alt_km"]) or NEEDED - set(m["exif"]):
            raise SystemExit(f"{pid}: incomplete catalogue page or EXIF: {m}")
        print(pid, m["time"], m["nadir"], m["alt_km"], m["exif"]["FocalLength"], flush=True)
        path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def _run(args):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(HERE.parent), str(EXAMPLES), os.environ.get("PYTHONPATH", "")]))  # fmt: skip
    print("$", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, env=env)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("--globe", type=Path, required=True, help="a global product of 2026-09-22")
    p.add_argument("--memory-fraction", type=float, default=0.6)
    p.add_argument("--search-poses", action="store_true",
                   help=f"search for each camera's pose again instead of using {POSES.name}")
    a = p.parse_args()
    t0 = time.time()
    root = CACHE / "iss"
    photos, runs = root / "photos", root / "runs"
    meta = download(photos)
    runs.mkdir(parents=True, exist_ok=True)
    poses = {}
    for group, width in (([k for k in meta if int(k[-6:]) < LEVANT], 4096),
                         ([k for k in meta if int(k[-6:]) >= LEVANT], 8192)):  # fmt: skip
        part = runs / f"poses-{width}.json"
        if not a.search_poses or not part.exists():  # the fixed poses: always render again
            _run([EXAMPLES / "validate_iss.py", "--globe", a.globe, "--photos", photos,
                  "--output", runs, "--env-width", width, "--only", ",".join(group),
                  "--memory-fraction", a.memory_fraction,
                  *([] if a.search_poses else ["--poses", POSES])])  # fmt: skip
            (runs / "poses.json").replace(part)
        poses.update(json.loads(part.read_text(encoding="utf-8")))
    (runs / "poses.json").write_text(json.dumps(poses, indent=1), encoding="utf-8")
    _run([EXAMPLES / "validate_iss_report.py", "--photos", photos, "--runs", runs,
          "--globe", a.globe, "--block", 16, "--exclude", ",".join(EXCLUDED)])  # fmt: skip
    result = json.loads((runs / "report.json").read_text(encoding="utf-8"))
    s = result["summary"]
    held = list(s["held_out_scene_offsets_stops"].values())
    numbers = {k: s[k] for k in SUMMARY}
    numbers.update({"held_out_range_stops": [min(held), max(held)], "scenes": s["scenes"],
                    "offsets_stops": {k: v["offset_stops"] for k, v in result["photos"].items()},
                    "poses": {k: v["pose_deg"] + [v["corr"]] for k, v in poses.items()},
                    "excluded": list(EXCLUDED), "globe": a.globe.name})  # fmt: skip
    checks = {
        "photographs >= 35": (s["photos"], ">=", 35),
        "photographs <= 35": (s["photos"], "<=", 35),
        "settings' span >= 1.655 stops": (s["exposure_range_stops"], ">=", 1.655),
        "settings' span <= 1.665 stops": (s["exposure_range_stops"], "<=", 1.665),
        "offsets' std. dev. (0.13 stops)": (s["offset_spread_stops_sd"], "<=", 0.135),
        "held out, std. dev. (0.19 stops)": (s["held_out_spread_stops_sd"], "<=", 0.195),
        "gamma >= 0.825": (s["fit_gamma"], ">=", 0.825),
        "gamma <= 0.835": (s["fit_gamma"], "<=", 0.835),
        "18 % grey vs ISO 12232 >= -0.975 stops": (s["fit_vs_iso_stops"], ">=", -0.975),
        "18 % grey vs ISO 12232 <= -0.875 stops": (s["fit_vs_iso_stops"], "<=", -0.875),
    }  # fmt: skip
    return report("iss_exposure", "35 ISS photographs, settings over 1.66 stops: one response "
                  "(gamma 0.83) leaves 0.13 stops, 0.19 held out; 18 % grey 0.9 stop below "
                  "ISO 12232 (docs/model.md)", checks, numbers, time.time() - t0)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
