# Mars

The same server, client, steps and engines with Mars under the satellite. A product whose
`meta.json` says `"body": "mars"` is served by `MarsRenderer`; the Earth's path is untouched.

![Valles Marineris from 224 km](images/mars_valles.jpg)

```bash
pip install -e ".[fast,mars]"
orbital-worlds mars-download --raw ~/mars/raw                       # ~20 GB, once
orbital-worlds mars-build --raw ~/mars/raw --output ~/mars/product  # 13 GB, ~15 minutes
python examples/moon_mars_orbit.py --globe ~/mars/product --body mars --output runs/mars
```

The build maps the sources in memory: 40 GB of it free, or it is slower. A product made before the
clouds, the frost or the dates' dust gets them alone, in some minutes, with `mars-build --weather`.

The first renderer of a product makes the tables of the light its air scatters more than once
(`air.npz`, 1.1 GB): three minutes on a GPU, hours on a CPU.

## With an engine

- The stage is `orbital_worlds.mars.MarsStage` in place of `StageFrame` (same methods), and
  `circular_orbit` that of `orbital_worlds.mars`.
- In a steps file, `"body": "mars"`; `python -m orbital_worlds.steps --body mars` writes a demo.
- The frame called `ecef` in the protocol is Mars's fixed one (IAU, planetocentric x to the prime
  meridian); `eci`, the ICRF's axes at Mars's centre.
- 224 km over Mars is what 420 km is over the Earth: the same share of the radius. The product's
  texel, 208 m, is the Earth's 490 m seen from there or finer.

![Olympus Mons under its clouds, Ls 97](images/mars_olympus.jpg)

## The model

- **Relief** and its shadows, marched as the Moon's, on the ellipsoid.
- **Ground**: Hapke's function with the parameters fitted to CRISM (Vincendon 2013), its brightening
  against the Sun by Hubble's visits (CRISM looks from 30 deg of phase on); how bright by
  TES, the colour from the planet's spectra, the detail of the Viking orbiters' mosaic; the level of
  each channel, and how it goes with TES's albedo, corrected with Hubble's photographs (below).
- **Dust in the air**: how much of each colour it absorbs, as retrieved from orbit (Wolff et al.
  2009, brought to the smaller grains of a year without a storm); its extinction and its forward
  peak are those of the same kind of model of the grains (Vincendon et al. 2015), not measured;
  what they send back towards the Sun, that no rover sees (their skies end at some 150 - 160 deg:
  Chen-Chen et al. 2019), is Hubble's too: 2.7, 2.2 and 1.25 times that model's at 180 deg, in red,
  green and blue;
  **the amount is the date's** from July 1998 to December 2022 (Mars years 24 to 36), a map each 1.5 deg
  of season from the daily ones (Montabone et al. 2015 and later versions), with the global storms of
  2001, 2007 and 2018 (below); on any other date, a typical year's without a storm. Under a depth of
  dust over 0.8 the grains are a storm's: they absorb more, as fitted to Hubble's visit of September
  2001. The height of its top is by season and latitude.
  Its light: what is scattered once, integrated along the ray through a spherical air; what
  is scattered again, from tables of the full transfer equation solved over the sphere, the dust and
  the clouds together (32 streams, delta-M): 756 columns of air, by the height of the dust's top, its
  depth and the clouds' depth and height, and each cloud with three thicknesses; the light between
  ground and sky; and the Sun reddened on its way down. What the grains diffract more than once broadens the glow around the Sun.
- **The thin haze** over the dust, from ~25 to ~70 km, higher and thicker when the dust's top is high:
  the medians of the Sun's occultations seen by NOMAD-UVIS (Flimon et al. 2025 and BIRA-IASB's set of
  dust and ice with it), as spheres of ice of 0.5 um, that nine tenths of it are at 60 km.
  It takes no light, in what is scattered once and in the tables. In a storm there is no more of it
  than under a depth of 0.8: what is over that is dust.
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
  is where its edge is seen in the visible. How bright it is, by the sunlight of its day:
  the spring's as an albedo of 0.4, that of Schmidt et al. 2010, and in the little light of autumn
  and winter a third of that, hardly brighter than the ground: so is it in Hubble's photographs, in
  both hemispheres.
- **The satellite's Sun** dims and reddens when it sets behind the air (`MarsStage.sunlight`), and
  the environment map has the planet and its glowing limb.

![The same side in May and in the storm of July 2018](images/mars_storm.jpg)

## Exposure

The automatic white is the Moon's (docs/moon.md) for a ground as bright as Mars's, and it looks at
the air too: a limb that glows against the Sun over a ground in shadow is not burnt, up to half a
stop over the exposure of midday.

A satellite closes the exposure as over the Moon, never further than for a white panel in the Sun:
the Sun's own reflection in a foil or a panel burns, as in a photograph.

## Speed

RTX 5080, 1920 x 1080 a camera, 2 x 2 rays, the server's composition included
(`examples/moon_mars_orbit.py --body mars --no-images --panel`): 61 steps a second with one camera,
31 with two, 21 with three, 16 with four.

## Checked

| What | Against | Result |
|---|---|---|
| Sun, axis and season | JPL Horizons, 4 dates from 2018 to 2030 | 0.012 deg |
| Light scattered by the dust, plane | DISORT, the haze a layer over the dust | within 1 % |
| Limb by day through a spherical air | a Monte Carlo written apart, depths of 0.2 - 1.5 | 4 % rms, 9 % at worst |
| Limb with the Sun on the horizon or up to 6 deg under it | the same | 6 % rms, -16 to +4 % |
| The limb with a cloud of 0.2, 0.6 and 1.5 | the same | 4 % rms by day, 4 - 7 % in twilight, 17 % at worst |
| The same in eleven other airs: dust of several depths and tops, clouds of 0.04 - 1.2, 10 - 33 km high and of several thicknesses | the same (errors of up to 8 % in its faintest points) | 4 - 8 % rms by day, 5 - 11 % in twilight; single points 23 % too dark to 29 % too bright, the last under a storm's depth of 2.4 |
| The limb against the Sun, on the coarse grid | a ray of it by the pixel, 4 times the steps | 0.2 % rms of its brightest, 2 % at worst |
| A cloud of 0.6 over the dust | the same, from over the ground, red and blue | within 12 % |
| Limb by day at 10 - 30 km, red | HRSC (Stenzel et al. 2011, Fig. 4b), I/F of 0.16 - 0.21 | 0.07 - 0.16, by season |
| The same at 40 and 60 km | the same, 0.11 and 0.03, a mean of all seasons | 0.02 and 0.00 at Ls 40, 0.08 and 0.02 at Ls 190, 0.12 and 0.06 at Ls 270 |
| Limb against the Sun, phase of 173.5 deg | CaSSIS (Thomas et al. 2025), brightest at 34 - 35 km, I/F ~1, blue 1.2 - 1.3 times the red | 43 km, 0.6 - 0.8, 1.28 times: that day the haze ended lower than its median |
| A whole view, 24 Feb 2007 | Rosetta's OSIRIS photograph, from Horizons' position | the same places, the south's cap and the north's hood in theirs; over the disc, aligned and smoothed, a correlation of 0.97, 0.92 and 0.79 in the bands of its orange, green and blue filters (taken at 649, 535 and 480 nm; the photograph is not calibrated) |
| The whole disc, calibrated, at phases of 0 - 40 deg | 15 visits of Hubble's WFPC2, 1997 - 2007, kept apart from the fit of the ground | +2, +2 and +6 % (red, green, blue), 8, 8 and 16 % rms by places of some 150 km |
| The global storm of 2001, 10 Aug | a visit of the same, not used for the storm's grains | -3, +14 and +14 %, 6, 16 and 16 % rms; with a typical year's dust, -18, -7 and +4 %, 27, 14 and 10 % |
| The seasonal frost, in both hemispheres | Hubble's, each epoch left out of the fit in turn | no bias, 16, 17 and 20 % rms |
| The north's lasting ice, Ls 97 - 139 | the same, not used for it | +10, +3 and -6 % in the median of 14 visits; from one to another, 0.6 - 1.5 times |

Hubble's radiance is brought to the camera's channels through its filters (4 to 7 a visit); 11 other
visits, one of them in the global storm of 2001, set three numbers a channel: the ground's level, its
slope by the albedo, and the dust's light sent back. One visit whose header gives a wrong
orientation was left out. HRSC's, CaSSIS's and Rosetta's were not used to fit anything. The Monte Carlo is a program apart
(errors of 0.1 %) and no factor is fitted to it; but the tables' columns, and how they are read
between them, were chosen looking at these same airs. DISORT's comparison runs with `PythonicDISORT` installed
(extra `table`).

## Limits

- The clouds are those of a day of Mars year 33 (2015 - 2017), seen at 3 in the afternoon: not the
  date's, they do not move, and a map stands for 10 deg of season (some 19 days; that
  of 280 - 290 is of 291 - 295: there are no maps before).
  Nothing under ~7 km has a shape. The polar night was not seen: a hood ends in a guess.
- In deep twilight, between two values of the tables, the light left is up to 23 % too dark; in a storm
  (a depth of 2.4) up to 29 % too bright, and what is under a thousandth of the Sun's, up to 1.6 times.
- With crystals of 1.5 um and not 3 the maps' depths would be a third too great (Wolff et al. 2019).
- Before July 1998 and after December 2022 the dust is a typical year's: no map exists for dates to come.
- In a storm the dust's top does not rise: only its amount and its colour are the storm's. How much
  more its grains absorb was fitted, not measured: in red and green it is about what Wolff et al. 2009
  retrieve, in blue three times as much. The satellite's own Sun, when it sets behind the air, sees a
  typical year's.
- The thin haze is a median: from day to day it ends 10 km higher or lower, or there is none. Here it
  goes with the dust's amount, and no map says where it is.
- Blue is the least sure channel: some 18 % too bright at phases of 30 - 40 deg, and in the storm too.
- How much light the dust sends back towards the Sun is not measured apart from the ground: both come out
  of Hubble's discs, and their sum is what is checked. The 15 visits kept apart chose between a few
  forms of the ground's brightening: they are not wholly blind.
- The north's ice is one brightness all over, and the same all summer.
- The relief has the seams of its source: straight steps of some metres between HRSC's strips and
  MOLA, and spikes within 2 deg of the poles, where MOLA has no tracks. A low Sun shows them.
- Heights are over the areoid and drawn over the ellipsoid: up to some km apart over thousands.

## Sources

`mars-download` brings the relief (HRSC and MOLA's blend at 200 m, Fergason et al. 2018), the
Viking's mosaics (MDIM 2.1, 232 m, and the colour one, 925 m), HRSC's colour (Michael et al. 2025, DLR), TES's albedo
(Christensen et al. 2001, ASU), the clouds' maps (MARCI, Malin Space Science Systems: cite Wolff et
al. 2019, Icarus 332, 24), the frost's (Diniega et al. 2025, PSJ 6, 209; ASU) and the dust's
(Montabone et al. 2015, Icarus 251, 65; the Internet Archive's copy). The comparison with Hubble used
its archive (MAST), the Sun's spectrum of CALSPEC and JPL Horizons' geometry; none of it is in the
product. These last are
**CC BY-SA 3.0**: a product built with them carries that licence.
