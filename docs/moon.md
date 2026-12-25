# The Moon

The same server, client, steps and engines with the Moon under the satellite. The Earth's path is
untouched: a product whose `meta.json` says `"body": "moon"` is served by `MoonRenderer`.

![Copernicus from 114 km](images/moon_copernicus.jpg)

```bash
pip install -e ".[fast,moon]"
orbital-worlds moon-download --raw ~/moon/raw                       # ~21 GB, once
orbital-worlds moon-build --raw ~/moon/raw --output ~/moon/product  # 13 GB, a few minutes
python examples/moon_mars_orbit.py --globe ~/moon/product --output runs/moon --cameras 3
```

## With an engine

- The stage is `orbital_worlds.moon.MoonStage` in place of `StageFrame` (same methods: `lvlh`,
  `from_eci`, `sun`, `sunlight`) and `circular_orbit` that of `orbital_worlds.moon`.
- In a steps file, `"body": "moon"` in the step; `python -m orbital_worlds.steps --body moon` writes
  a demo. The examples of Blender, MuJoCo and Isaac Sim take it as it is.
- The frame called `ecef` in the protocol is the Moon's fixed one (IAU mean Earth / rotation axis);
  `eci`, the ICRF's axes at the Moon's centre.
- Presets that only concern the Earth's air and clouds change nothing here. `supersample` and
  `scale` do what they do over the Earth.

## Which orbit, which texel

A low orbit of the Earth, 420 km, is 6.6 % of its radius; the same share of the Moon's is 114 km:
same horizon, same curvature in the image. The Earth's 490 m texels seen from 420 km are 133 m seen
from 114 km; the product has 111 m (273 texels a degree).

## The model

- **Relief**, marched per ray: SLDEM2015 within 60 deg of the equator, LOLA's polar grids beyond.
- **Shadows** marched to the Sun over the same relief, with the penumbra of the Sun's disc; the
  steps shorten where the ray grazes the ground.
- **Reflectance**: LROC WAC's normalised mosaic at 643 nm, its colour from 415, 566 and 643 nm, and
  Hapke's function for the angles (Sato et al. 2014), with the parameters of a sea or of the
  highlands by how dark the place is: a sea sends more light back the way it came.
- **Limb**: sharp, bright up to its last pixel, and black right after it. The Moon has no air, and
  its soil sends light back at grazing views: its limb does not darken as a ball's does.
- **The Earth** in the sky where the ephemerides put it, with its phase, drawn by the Earth's own
  renderer once a date from `--sky-earth <the Earth's global product>` (without it, a plain disc of
  the same brightness). It lights the Moon's night side, and the satellite through the environment.
- **Eclipses** of both kinds from the same ephemerides: the Earth over the Sun darkens the Moon and
  the satellite (penumbra by the share of the Sun left, umbra by the light the Earth's air bends
  into it, red), and the ring of that air shows around the Earth.
- **Exposure** metered on the sunlit ground alone.

The product is 512 x 512 blocks in 6 levels. Those a view needs are found from their bounding
spheres and kept in one atlas on the GPU (1.6 GB) that all the cameras share: the image depends on
the view alone, not on what was rendered before.

## Speed

RTX 5080, 1920 x 1080 a camera, the server's composition included (`examples/moon_mars_orbit.py
--no-images --panel`), steps a second. A Sun near the horizon is the worst case of the shadows.

| Cameras | 2 x 2 rays, Sun at mid height | 2 x 2 rays, Sun at the horizon | 1 ray |
|---|---|---|---|
| 1 | 110 | 85 | 104 |
| 2 | 52 | 42 | |
| 3 | 33 | 27 | |
| 4 | 24 | 21 | 40 |

## Checked

| What | Against | Result |
|---|---|---|
| Relief and shading, Copernicus | an LROC WAC photograph | correlation 0.88 (0.92 smoothed at 2 px), 1.4 px apart |
| Shadows, 4 places, Sun at 2 to 12 deg | a march of 4000 steps | > 10 % off in 0.01 % of the pixels or fewer |
| Highest and lowest points | 10 786 and -9 130 m | 10 780 and -9 127 m |
| Sun and Earth seen from the Moon | JPL Horizons | 1 to 19 arcsec, 3 km |
| Limb over the ground 80 pixels in | 3 Apollo photographs, 1.10 - 1.34 | 1.16, and 0 in the first pixel out |
| Automatic exposure, 6 heights of the Sun | the exposures of Apollo's crews | within 0.6 EV |
| Colour | the ROLO telescope's model | ~1 % |
| Angles (Hapke's function) | two empirical fits of LROC's | 8 - 12 % |
| The same, seas and highlands, phases of 5 to 90 deg | LROC's own maps of the parameters, 40 N - 40 S (the line was fitted to their medians) | 1 - 2 % rms, 4 % in the seas at 90 deg (a single set for the whole Moon: up to 8 %) |
| Penumbra | Mallama 2022's magnitudes | +-0.05 - 0.1 mag |

The Sun of the photograph of Copernicus is not known here: it was fitted (azimuth 258, elevation 36 deg) and
its histogram matched, so that row checks shapes and shadows, not brightness.

## Limits

- **Provisional**: the absolute level and its change with the phase angle, +-15 %: Sato et al.
  give no absolute uncertainty. LROC's mosaic normalised at 60 deg is 10 % under what its own maps
  of parameters give there, and the one used here, at 30 deg, 3 - 5 % over.
- LROC looked straight down: views more than ~30 deg from the vertical, the limb above all, phases
  over 97 deg and a Sun lower than 15 deg are Hapke's function carried past the data.
- The umbra's brightness changes by a factor of some units from one eclipse to the next, with the
  clouds and the ash in the Earth's air: here it is a clean eclipse's, fitted to one (2011).
- An environment map narrower than ~256 pixels may miss the Earth's 1.9 degrees.
- No light bounced from one slope into the shadow of another: by brute force in six places of the
  relief it would be 0.0005 - 0.006 of the Sun's (0.013 at most), 1 to 6 levels of 255 in the image.
- Detail ends at ~100 m: below ~60 km the ground looks soft.
- The relief's sources have small steps of their own (along some meridians of whole degrees, and
  where the two meet at 60 deg N and S) and a few false peaks: under a low Sun, faint straight
  lines and needles of shadow.
