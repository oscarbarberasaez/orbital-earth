# Mars

The same server, client, steps and engines with Mars under the satellite. A product whose
`meta.json` says `"body": "mars"` is served by `MarsRenderer`; the Earth's path is untouched.

![Valles Marineris from 224 km](images/mars_valles.jpg)

```bash
pip install -e ".[fast,mars]"
orbital-earth mars-download --raw ~/mars/raw                       # ~17 GB, once
orbital-earth mars-build --raw ~/mars/raw --output ~/mars/product  # 13 GB, ~15 minutes
python examples/moon_mars_orbit.py --globe ~/mars/product --body mars --output runs/mars
```

The build maps the sources in memory: 40 GB of it free, or it is slower.

## With an engine

- The stage is `orbital_earth.mars.MarsStage` in place of `StageFrame` (same methods), and
  `circular_orbit` that of `orbital_earth.mars`.
- In a steps file, `"body": "mars"`; `python -m orbital_earth.steps --body mars` writes a demo.
- The frame called `ecef` in the protocol is Mars's fixed one (IAU, planetocentric x to the prime
  meridian); `eci`, the ICRF's axes at Mars's centre.
- 224 km over Mars is what 420 km is over the Earth: the same share of the radius. The product's
  texel, 208 m, is the Earth's 490 m seen from there or finer.

## The model

- **Relief** and its shadows, marched as the Moon's, on the ellipsoid.
- **Ground**: Hapke's function with the parameters fitted to CRISM (Vincendon 2013); how bright by
  TES, the colour from the planet's spectra, the detail of the Viking orbiters' mosaic.
- **Dust in the air**: the extinction, colour and forward peak measured on Mars (Wolff et al. 2009),
  the amount from daily maps of a year without a global storm, the height of its top by season and
  latitude. Its light: what is scattered once, integrated along the ray through a spherical air; what
  is scattered again, from tables of the full transfer equation (8 streams, 8 azimuthal orders,
  delta-M); the light between ground and sky; and the Sun reddened on its way down.
- **CO2**: Rayleigh's scattering, small beside the dust (some thousandths of an optical depth).
- **Refraction**: the Sun's disc is lifted at the limb; the ray itself moves 12 m at its lowest point
  over a horizon 1200 km away, below a pixel, and is left straight.
- **Twilight and the blue glow** around the setting Sun come out of the dust's phase function, that
  is narrower in blue: nothing is painted.
- **Ice haze** of the aphelion's cloud belt (Ls 40 - 150, 10 S - 30 N), smooth. *Provisional.*
- **The satellite's Sun** dims and reddens when it sets behind the air (`MarsStage.sunlight`), and
  the environment map has the planet and its glowing limb.

## Exposure

The automatic white is the Moon's (docs/moon.md) for a ground as bright as Mars's, and it looks at
the air too: a limb that glows against the Sun over a ground in shadow is not burnt, up to half a
stop over the exposure of midday.

A satellite closes the exposure as over the Moon, never further than for a white panel in the Sun:
the Sun's own reflection in a foil or a panel burns, as in a photograph.

## Speed

RTX 5080, 1920 x 1080 a camera, 2 x 2 rays, the server's composition included
(`examples/moon_mars_orbit.py --body mars --no-images --panel`): 65 steps a second with one camera,
35 with two, 23 with three, 17 with four.

## Checked

| What | Against | Result |
|---|---|---|
| Sun, axis and season | JPL Horizons, 4 dates from 2018 to 2030 | 0.012 deg |
| Light on the ground through the dust | DISORT, 0.1 - 2 of depth | within 0.45 % |
| Light sent up by the dust | DISORT | 1.5 % rms, 7 % at worst |
| Limb and nadir through a spherical air | a Monte Carlo written apart, depth 0.5 | +-5 %, 7 % at worst |
| The same with depths of 0.2 and 1.5 | the same | +-5 % (one very faint point 19 %), -1 to -10 % |
| Limb with the Sun 2 deg under the horizon | the same | -15 to -24 %: too dark |
| The limb against the Sun, on the coarse grid | a ray of it by the pixel, 4 times the steps | 0.2 % rms of its brightest, 2 % at worst |
| Limb by day at 10 - 30 km, red | HRSC (Stenzel et al. 2011, Fig. 4b), I/F of 0.16 - 0.21 | 0.09 - 0.19 from Ls 190 to 270, 0.03 - 0.17 at Ls 40 |
| The same at 60 km | the same, 0.03 | 0.002: the high haze is missing |
| Limb against the Sun, phase of 173.5 deg | CaSSIS (Thomas et al. 2025), brightest at 34 - 35 km, I/F ~1 | 32.5 km, 0.65 |
| A whole view, 24 Feb 2007 | Rosetta's OSIRIS photograph, from Horizons' position | the same places; the photograph has clouds and frost the model has not |

HRSC's, CaSSIS's and Rosetta's were not used to fit anything. The Monte Carlo is a program apart,
but one factor was fitted to it, at a depth of 0.5: what weakens, high over the ground, the light
scattered more than once. DISORT's comparison runs with `PythonicDISORT` installed (extra `table`).

## Limits

- **Provisional**: no clouds of water ice with a shape (the belt is a smooth haze; no caps of cloud
  over the volcanoes, no polar hoods).
- The dust is a typical year's, not the date's: no map exists for dates to come, nor global storms.
- The caps are the residual ones of HRSC's mosaic all year: the frost of winter, down to ~50 deg,
  is not there.
- Over ~40 km the air is too dark: the thin haze that is seen up there is not in the dust's profile.
- The colour of the north cap (cream: ice with dust) is HRSC's mosaic's, not checked against another.
- The relief has the seams of its source: straight steps of some metres between HRSC's strips and
  MOLA, and spikes within 2 deg of the poles, where MOLA has no tracks. A low Sun shows them.
- The deep twilight is up to a quarter too dark (the tables are of a flat air).
- Heights are over the areoid and drawn over the ellipsoid: up to some km apart over thousands.

## Sources

`mars-download` brings the relief (HRSC and MOLA's blend at 200 m, Fergason et al. 2018), the
Viking's mosaic (MDIM 2.1, 232 m), HRSC's colour (Michael et al. 2025, DLR), TES's albedo
(Christensen et al. 2001, ASU) and the dust's maps (Montabone et al. 2015, Icarus 251, 65; the
Internet Archive's copy). These last are **CC BY-SA 3.0**: a product built with them carries that
licence.
