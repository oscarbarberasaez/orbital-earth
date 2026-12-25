"""Two-line elements of the VIIRS satellites from CelesTrak, for the seams of the daily mosaics.

CelesTrak serves the current elements. The orbital plane of these sun-synchronous satellites
(and so their ground track) holds to a few km over weeks, so recent elements serve for a date a
few weeks back; for older dates use elements of that epoch. Data: CelesTrak (from the US Space
Force's space-track.org catalogue); see its Usage Policy, https://celestrak.org/usage-policy.php.
"""

import urllib.request
from pathlib import Path

URL = "https://celestrak.org/NORAD/elements/gp.php?CATNR={catnr}&FORMAT=TLE"
CATALOGUE = {"NOAA21": 54234, "NOAA20": 43013, "SNPP": 37849}
AGENT = "orbital-worlds/0.1"


def download(folder, satellites=tuple(CATALOGUE)):
    """<folder>/<SAT>.txt for each satellite; returns their paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in satellites:
        request = urllib.request.Request(URL.format(catnr=CATALOGUE[name]),
                                         headers={"User-Agent": AGENT})  # fmt: skip
        with urllib.request.urlopen(request, timeout=60) as response:
            text = response.read().decode("ascii")
        if not any(line.startswith("1 ") for line in text.splitlines()):
            raise RuntimeError(f"no elements for {name}: {text[:200]!r}")
        path = folder / f"{name}.txt"
        path.write_text(text)
        paths.append(path)
    return paths


def read(path):
    """The two element lines of a TLE file."""
    return [x for x in Path(path).read_text().splitlines() if x.startswith(("1 ", "2 "))][:2]
