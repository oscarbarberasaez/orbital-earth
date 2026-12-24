# Mars

The same server, client, steps and engines with Mars under the satellite. A product whose
`meta.json` says `"body": "mars"` is served by `MarsRenderer`; the Earth's path is untouched.

![Valles Marineris from 224 km](images/mars_valles.jpg)

```bash
pip install -e ".[fast,mars]"
orbital-earth mars-download --raw ~/mars/raw                       # ~19 GB, once
orbital-earth mars-build --raw ~/mars/raw --output ~/mars/product  # 13 GB, ~15 minutes
python examples/moon_mars_orbit.py --globe ~/mars/product --body mars --output runs/mars
```

The build maps the sources in memory: 40 GB of it free, or it is slower. A product made before the
clouds and the frost gets them alone, in a minute, with `mars-build --weather`.

The first renderer of a product makes the tables of the light its air scatters more than once
(`air.npz`, 0.9 GB): two minutes on a GPU, hours on a CPU.

## With an engine

- The stage is `orbital_earth.mars.MarsStage` in place of `StageFrame` (same methods), and
  `circular_orbit` that of `orbital_earth.mars`.
- In a steps file, `"body": "mars"`; `python -m orbital_earth.steps --body mars` writes a demo.
- The frame called `ecef` in the protocol is Mars's fixed one (IAU, planetocentric x to the prime
  meridian); `eci`, the ICRF's axes at Mars's centre.
- 224 km over Mars is what 420 km is over the Earth: the same share of the radius. The product's
  texel, 208 m, is the Earth's 490 m seen from there or finer.

![Olympus Mons under its clouds, Ls 97](images/mars_olympus.jpg)

## The model

- **Relief** and its shadows, marched as the Moon's, on the ellipsoid.
- **Ground**: Hapke's function with the parameters fitted to CRISM (Vincendon 2013); how bright by
  TES, the colour from the planet's spectra, the detail of the Viking orbiters' mosaic.
- **Dust in the air**: how much of each colour it absorbs, as retrieved from orbit (Wolff et al.
  2009, brought to the smaller grains of a year without a storm); its extinction and its forward
  peak are those of the same kind of model of the grains (Vincendon et al. 2015), not measured;
  the amount from daily maps of a year without a global storm, the height of its top by season and
  latitude. Its light: what is scattered once, integrated along the ray through a spherical air; what
  is scattered again, from tables of the full transfer equation solved over the sphere, the dust and
  the clouds together (32 streams, delta-M): 630 columns of air, by the height of the dust's top, its
  depth and the clouds' depth and height, and each cloud with three thicknesses; the light between
  ground and sky; and the Sun reddened on its way down. What the grains diffract more than once broadens the glow around the Sun.
- **CO2**: Rayleigh's scattering, small beside the dust (some thousandths of an optical depth).
- **Refraction**: the Sun's disc is lifted at the limb; the ray itself moves 12 m at its lowest point
  over a horizon 1200 km away, below a pixel, and is left straight.
- **Twilight and the blue glow** around the setting Sun come out of the dust's phase function, that
  is narrower in blue: nothing is painted.
- **Clouds of water ice**: MARCI's daily maps of the same year (Wolff et al. 2019), a day every
  10 deg of season, the gaps between its orbits filled from the days next to it (one gives way to
  the next in a day): the aphelion's belt,
  the caps over the volcanoes, Hellas, the edges of the polar hoods. A layer at the height CRISM saw
  at the limb by season and latitude (Smith et al. 2013), over the volcanoes' tops. They take no
  light; how they spread it is the phase function their maps were made with (droxtals of 3 um, the
  same paper's Fig. 9), like the one seen from orbit in the visible (Clancy et al. 2003), with the
  peak of what they diffract; their light scattered more than once is the dust's tables', and they
  throw a soft shadow, light the ground and are lit by it. With the Sun under the horizon its light
  crosses them twice.
  What the maps have over the ground's ice and within 2 deg of it is left out: beside the caps their
  depth falls from 0.2 - 0.7 to a tenth in that distance, at both poles and in all seasons, and that is
  the ice of the ground taken for a cloud. Over it the clouds are a guess, from those around.
- **The lasting ice of the caps**: the south's is HRSC's. HRSC saw the north's through a haze, that
  hides half of it: its shapes are those of the Viking's colour mosaic, moved some 9 km to agree with
  the finer one and with the relief (under 2 km off now), and its brightness OMEGA's, an albedo of 0.5
  (Langevin et al. 2005: ~0.5 over the ice at 1.085 um, 0.46 - 0.52 in the crater Korolev and up to
  0.7 in small bright places, that are not brighter here).
- **Frost of CO2** by season: the map of where it is likely (Diniega et al. 2025), cut where the caps
  have the areas of Piqueux et al. 2015; but the south's that withdraws, at a chance of a half, that
  is where its edge is seen in the visible. How bright it is, Schmidt et al. 2010's; its colour, the
  bright seasonal cap's (James et al. 2005).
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
(`examples/moon_mars_orbit.py --body mars --no-images --panel`): 64 steps a second with one camera,
31 with two, 21 with three, 16 with four.

## Checked

| What | Against | Result |
|---|---|---|
| Sun, axis and season | JPL Horizons, 4 dates from 2018 to 2030 | 0.012 deg |
| Light scattered by the dust, plane | DISORT | within 1 % |
| Limb by day through a spherical air | a Monte Carlo written apart, depths of 0.2 - 1.5 | 3 % rms, 9 % at worst |
| Limb with the Sun on the horizon or up to 6 deg under it | the same | 4 % rms, -13 to +6 % |
| The limb with a cloud of 0.2, 0.6 and 1.5 | the same | 5 - 6 % rms by day, 7 - 10 % in twilight; single faint points up to 45 % too bright |
| The same in eleven other airs: dust of several depths and tops, clouds of 0.04 - 1.2, 10 - 33 km high and of several thicknesses | the same | 3 - 6 % rms by day, 4 - 10 % in twilight; the eleventh, below, 10 and 18 %; single points up to 28 % off in the ten |
| The limb against the Sun, on the coarse grid | a ray of it by the pixel, 4 times the steps | 0.2 % rms of its brightest, 2 % at worst |
| A cloud of 0.6 over the dust, plane | the plane Monte Carlo, red and blue | within 12 % |
| Limb by day at 10 - 30 km, red | HRSC (Stenzel et al. 2011, Fig. 4b), I/F of 0.16 - 0.21 | 0.07 - 0.18 from Ls 190 to 270, 0.05 - 0.15 at Ls 40 |
| The same at 60 km | the same, 0.03 | 0.003: the high haze is missing |
| Limb against the Sun, phase of 173.5 deg | CaSSIS (Thomas et al. 2025), brightest at 34 - 35 km, I/F ~1 | 33.5 km, 0.6 |
| A whole view, 24 Feb 2007 | Rosetta's OSIRIS photograph, from Horizons' position | the same places, the south's cap and the north's hood in theirs; over the disc, aligned and smoothed, a correlation of 0.97 in red and 0.79 in blue |

HRSC's, CaSSIS's and Rosetta's were not used to fit anything. The Monte Carlo is a program apart
(errors of 0.1 %) and no factor is fitted to it; but the tables' columns, and how they are read
between them, were chosen looking at these same airs. DISORT's comparison runs with `PythonicDISORT` installed
(extra `table`).

## Limits

- The clouds are those of a day of Mars year 33 (2015 - 2017), seen at 3 in the afternoon: not the
  date's, they do not move, and a map stands for 10 deg of season (some 19 days; that
  of 280 - 290 is of 291 - 295: there are no maps before).
  Nothing under ~7 km has a shape. The polar night was not seen: a hood ends in a guess.
- A cloud opaque, thin and high at once (a depth of 1.2, 5 km thick, at 33 km) is up to a third off,
  at the limb and in twilight. With the Sun 4 deg or more under the horizon, what is left of the
  light under a cloud, some ten thousandths of the limb's, is up to 1.8 times too bright.
- With crystals of 1.5 um and not 3 the maps' depths would be a third too great (Wolff et al. 2019).
- The dust is a typical year's, not the date's: no map exists for dates to come, nor global storms.
- Over ~50 km the air is that of most days, almost clear: in half of CRISM's profiles there is next
  to nothing up there, and in one of six a thin haze, as in HRSC's above, that is not here.
- The colour of the north's ice (its green and blue, 0.38 and 0.29 for a red of 0.50) is an estimate
  from HRSC's contrast between the ice and its troughs, its haze taken off by hand; its red is
  OMEGA's in the near infrared. It is one brightness all over, and the same all summer.
- The relief has the seams of its source: straight steps of some metres between HRSC's strips and
  MOLA, and spikes within 2 deg of the poles, where MOLA has no tracks. A low Sun shows them.
- Heights are over the areoid and drawn over the ellipsoid: up to some km apart over thousands.

## Sources

`mars-download` brings the relief (HRSC and MOLA's blend at 200 m, Fergason et al. 2018), the
Viking's mosaics (MDIM 2.1, 232 m, and the colour one, 925 m), HRSC's colour (Michael et al. 2025, DLR), TES's albedo
(Christensen et al. 2001, ASU), the clouds' maps (MARCI, Malin Space Science Systems: cite Wolff et
al. 2019, Icarus 332, 24), the frost's (Diniega et al. 2025, PSJ 6, 209; ASU) and the dust's
(Montabone et al. 2015, Icarus 251, 65; the Internet Archive's copy). These last are
**CC BY-SA 3.0**: a product built with them carries that licence.
