"""The eclipse table (`orbital_worlds.eclipse.sunlight_approx`, NumPy alone) against the full
model it tabulates (`orbital_worlds.sunlight`, PyTorch).

800 random cases in the penumbra: a place at random, an altitude from 180 km to 40 000 km
(log-uniform), and a Sun direction whose line from the place passes the Earth between 4 widths
of the solar disc below the limb and 12 above it (the cases of tests/test_eclipse.py, which
runs 120 of them). The difference is the sunlight's fraction in each of R, G and B.

Claim (docs/assets.md, "Eclipses"; README): within 0.013 at worst. CPU, a few minutes.

    python validation/eclipse.py
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
from _common import report

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from orbital_worlds.constants import EARTH_RADIUS  # noqa: E402
from orbital_worlds.eclipse import sunlight_approx  # noqa: E402
from orbital_worlds.render import sunlight  # noqa: E402
from test_eclipse import _grazing  # noqa: E402  (the cases of the unit test)


def main(cases=800):
    t0 = time.time()
    rng = np.random.default_rng(20261218)
    errors = []
    for _ in range(cases):
        altitude = math.exp(rng.uniform(math.log(180e3), math.log(40000e3)))
        width = math.sqrt((EARTH_RADIUS + altitude) ** 2 - EARTH_RADIUS**2) * math.radians(0.267)
        p, sun = _grazing(rng, altitude, rng.uniform(-4, 12) * width)
        full = sunlight(p, "2026-01-01T00:00:00Z", sun=sun)
        errors.append(float(np.abs(sunlight_approx(p, sun) - full).max()))
    errors = np.array(errors)
    return report(
        "eclipse",
        "the eclipse table within 0.013 of the full model over 800 penumbra cases "
        "(docs/assets.md)",
        {"worst over the cases": (errors.max(), "<=", 0.013)},
        {"cases": cases, "median": float(np.median(errors)),
         "p95": float(np.percentile(errors, 95)), "worst": float(errors.max())},
        time.time() - t0,
    )


if __name__ == "__main__":
    sys.exit(main())
