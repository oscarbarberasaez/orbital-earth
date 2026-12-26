# Changelog

All notable changes to orbital-worlds. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added

- **The Moon** under the same server, client, steps and engines: relief, shadows and reflectance at
  111 m, for orbits of ~114 km, with the Earth in its sky and the eclipses of both
  ([docs/moon.md](docs/moon.md)).
- **Mars** in the same way, at 208 m, for orbits of ~224 km, with the dust of its air: the limb's
  haze, the reddened Sun, the blue twilight, its clouds of water ice and the frost of its seasons
  ([docs/mars.md](docs/mars.md)).
- **Several cameras of one scene** in each step ([Several cameras](docs/assets.md#several-cameras)):
  the server draws each `sequence` with a camera of its own, and in Python there is
  `EarthRenderer.for_camera(name)`.
  - They share the globe, the clouds and the tiled patches: three views of a grasp that look at two
    places went from two patches assembled in every step (8.4 s) to two in 60 steps (0.18 s a step,
    0.08 with `--reuse world`).
  - With the reuse, a camera takes from the others' samples the ground they see in the same step: the
    second of two cameras a metre apart takes 3.9 ms of the GPU, not 6.7.
  - A camera that sees what another has drawn in the step has its image turned, with rays of its own
    only where that has none: stereo pairs, sensors side by side, and in `iterate` cameras turned to
    each other too. Four cameras of 1920 x 1080 that look the same way take 8.1 ms a step with
    `production`'s settings, one 7.9; turned 1 - 3° to each other, 17.9 (32.6 without it).
  - One camera draws the same images as before, to the bit.
- **A camera's optics and sensor** on the GPU, for hundreds of environments in a step
  (`orbital_worlds.sensor`, [docs/sensor.md](docs/sensor.md)): from the linear radiance to a sensor's
  digital numbers, with motion blur, the lens' blur and stray light, shot, dark and read noise,
  saturation and blooming, the ADC and an automatic exposure for each environment. Every stage has its
  switch, and the noise depends on the seed, the environment, the episode and the step alone. 64
  images of 256 x 256 take 1.4 - 2.3 ms on an RTX 5080. In a scene of several cameras each one says
  whether it is a real camera (`compose(sensor=)`) or a view to look at, which stays as it was. The
  stray light is the Sun's (`sun_seen`) and the sunlit Earth's, Moon's or Mars's out of the image
  (`body_seen`, an estimate).
- `EarthLightLoop(delay=)` and MuJoCo's `--environment-delay STEPS`: the steps from a map's
  request to its use, the same on every machine.

### Changed

- **The project is now orbital-worlds** (it was orbital-earth): the package is `orbital_worlds`, the
  command `orbital-worlds`. `import orbital_earth` (it warns), `python -m orbital_earth`, the
  `orbital-earth` command and the variables `ORBITAL_EARTH_COMPILE` and `ORBITAL_EARTH_CUDA_GRAPHS`
  still work. A simulation that reads the engine examples' answers itself must look for
  `ORBITAL_WORLDS_REPLY`, not `ORBITAL_EARTH_REPLY` (`orbital_worlds.steps.REPLY`).
- **The server's composition no longer waits for the GPU**: the next frame's Earth is launched
  while this one is still being drawn, and the GPU idles less (+10-20 % frames per second with
  MuJoCo, and with Blender but for `iterate` in closed loop; none measured in Isaac's `iterate`).
  - What the target uncovers is counted on the CPU, from the frame's own bytes.
  - The metering is launched whole and read in its thread; with `"reply": "none"` and a file, the
    8-bit image is made behind the answer.
  - The metering's percentiles are the CPU's: the exposure can change in its last digit, the
    images by one level of 255 in a few pixels.
- **Fewer slow steps with the engines**, the Earth's images the same to the bit:
  - the patch assembled ahead advances piece by piece on the GPU, and a frame no longer waits
    behind all its kernels (the worst frame of a handover ~90 → ~20 ms in the server);
  - what the kernels need of a patch is made with it, in the prefetch's thread, not in the frame
    that takes it;
  - the patch's box is found from the extreme points of the view, and the frame's small geometric
    tests send nothing to the GPU.
- **Less work on the CPU a frame**, which the GPU was waiting for. The Earth's images are the same to
  the bit.
  - The metering of the exposure is one kernel (the Warp backend), not ~20 small operations: the
    exposure can change in its last digits.
  - The reuse's geometric checks take a third of the time, and its small copies no longer wait for
    the GPU.
  - The reuse keeps each sample at its point of the lattice, not in an image and a table: ~570 MiB
    instead of ~630 at 1920 x 1080.
  - MuJoCo's reduction of a small target wakes as many threads as its pixels pay for.
- **The server no longer waits for the GPU to know how many rays a frame of `production` needs**
  (+14-33 % frames per second with MuJoCo), the Earth's images the same to the bit.
  - The list of the pixels with rays of their own (the limb, what a vehicle uncovers) is made and
    counted on the GPU: the server no longer waits for the count, that is for the whole frame in
    the queue, before it launches them.
  - An engine's pixels go up through three buffers in turn: a frame does not wait for the copy of
    the one before.
- **The clouds of the realtime Earth cost less and come out better** (the Warp backend's
  `quality="realtime"`, that is `iterate` and `production`): their images change.
  - The march takes its steps between the lowest base and the highest top of the clouds near each
    ray, in stretches of ~300 m of ground read at their middle, not from the highest top to the
    ground: 8 to 64 steps (8 to 40 in `iterate`) instead of 64 for every ray. The realtime
    environment maps take it too.
  - At 1080p with one ray a pixel the radiance's kernel takes 33 to 64 % less, and its mean error
    against the converged march falls by 48 to 73 % (0.32-0.46 levels of 255 to 0.12-0.18).
  - `RealtimeOptions(cloud_stride=0.0)` takes the exact march back; `quality="exact"` keeps it.
- **Less work a frame of `production`, on the CPU and on the GPU, and less to read for a patch**, the
  Earth's images the same to the bit:
  - The masks of the Earth's edge are one kernel, not ~20 small operations, and are not made when the
    whole view is ground; Warp's launches are recorded once and sent again.
  - The resolve does not look at the lattice points that can weigh nothing: 1.9 → 1.5 ms a frame of
    ground alone at 1080p.
  - The cache of the tiled maps' blocks holds at least the patch being assembled and keeps the ones
    its neighbour shares: the next patch reads 74 blocks from disk instead of 164, for ~0.5 GB more
    of the host's memory (2 to 2.5 GB with `production`'s patch).
- **`production`'s reuse serves in images over 1920 x 1080 as it does there**: the move of the view
  that cuts it grows with the image. It was 8 pixels a frame in all of them, and at 4K a camera at
  0.1 s a frame moved further: every frame was a cut, drawn whole. At 3840 x 2160: 73 → 28 ms a frame
  50° down and 57 → 26 ms 15° down, for ~0.4 GB more of the GPU's memory. Those images change.
- The reuse's geometry costs half on the GPU (the pixels' places on the lattice without a unit ray in
  double precision, the grown masks in short passes): 0.5-0.9 ms a frame of `production` at 1080p,
  the images the same but for the last digits (under 1e-3 of a pixel's radiance).
- **`production`'s reuse of the Earth's rays is cheaper, and serves near the limb too**
  ([Reuse](docs/assets.md#reuse)): the images of `production` change.
  - One ray for two pixels a frame, over 32 frames (before: one a pixel over 16): as many samples
    a pixel for half the rays.
  - The clouds' parallax between the frames is followed, and the change of the light with the
    direction of view put right: the ground seen grazing no longer needs its own rays, but for the
    last of it.
  - A new anchor of the lattice no longer renders its samples afresh: no step of ~0.24 s on the way.
  - Against 8 x 8 rays a pixel, in nine views at 1920 x 1080: the error under 2.0.0's in all, the
    flicker in eight (5-8 % over it in the one that looks 50° down, without the limb).
- `examples/orbit_target_video.py` keeps the preset's reuse (before: `--server-reuse none`): its wide
  shot is faster with it now (17-18 ms a frame against 27-28).
- MuJoCo's lights fitted to a new map are used from the fourth step after its request (before: the
  next step, which waited for the fit): the three steps between keep the lights before.
  `--environment-delay 1` is the former behaviour.
- On Windows, the server and the engine's process ask not to be slowed down as background work
  ("HighQoS"): without a window in the foreground, Windows may run them on a hybrid CPU's
  efficiency cores.

### Fixed

- **Isaac Sim: the Earth's light on satellites that bring a dome light of their own**, as Blender's
  USD export adds (`env_light`, its world). RTX draws one dome light, the model's took the place of
  the Earth's, and the satellite was lit by the Sun alone, with black shadows. The example leaves
  the models' dome lights out, and stops with an error when the Earth's does not light the scene
  (it only warned).

## [2.0.0] - 2026-12-21

The images change: the clouds are shaded from a radiative-transfer table instead of the
two-stream model; the camera's tone curve and exposure change (ACES on the luminance, no toe,
the levels times 0.6, the night's whites fitted again); water comes from a water mask, with
lakes, coasts and shallow sea floors of their own; the land takes the day's MODIS NBAR and a
BRDF; the clouds are told from the land, snow and reefs by new tests and moved more
coherently; and the engines' examples take presets.

### Added

- **Cloud reflectance from a DISORT+Mie table** (`cloud_shading="table"`, the default).
  - Mie for water droplets, with r_eff 10 µm and v_eff 0.1.
  - DISORT with 128 streams.
  - Exact single scattering.
  - Multiple scattering on a (τ, θ0, θ, φ) grid.
  - The VIIRS reflectance is inverted to optical depth at the satellite's own Sun.
  - **Accuracy:** median 0.66 % and p95 4.4 % against DISORT at 2160 points off the grid. The two-stream model at the same points had a median of 28 %.
  - **Cost:** ≤ 0.4 ms per 1080p view.
  - The table ships with the package. `orbital_earth/data/cloud_table.py` rebuilds it (extra `table`).
- **The Warp backend**, `EarthRenderer(backend="warp")` / `--backend warp` (`orbital_earth.fast`), with two qualities:
  - `quality="exact"`: the PyTorch image, up to rounding;
  - `quality="realtime"`: the air read from tables of the exact march, for video (42–49 fps at 1080p
    on an RTX 5080).
  - It runs on CUDA graphs and tiled patches with prefetch.
- **The render server (`orbital-earth serve`)** for engines in a closed loop:
  - shared memory on Windows;
  - reuse of the composed Earth's rays from frame to frame (`--reuse world`);
  - patch handover (`--handover prefetch|single`);
  - `--tiled-px`.
- **Reference images** (`tests/test_reference_images.py`): five small CPU views of a synthetic
  Earth held to stored float32 radiance in every CI job, torch and Warp each with its own
  tolerance; `tests/data/make_references.py` rebuilds them. docs/model.md gives what was
  measured between runs, operating systems, dependency versions, CPU and GPU, torch and Warp.
- **Presets `iterate` and `production`** in the Blender, MuJoCo and Isaac Sim examples.
- **Several vehicles in one step**: one scene in Blender and MuJoCo; Isaac Sim's stage is built with `pxr`.
- **`examples/isaac_vehicles.py`, plus docs:** `docs/multisatellite.md`, `docs/blender-multisatellite.md` and `docs/isaac-multisatellite.md`.
- **The day's aerosol.** `download --what aerosol --at T` fetches GEOS-FP's total aerosol
  optical depth at 550 nm (NASA GMAO, `tavg3_2d_aer_Nx`, OPeNDAP, no account) and `globe --at T`
  writes it into the product (`aerosol.npy`). The renderer scales the aerosol profile along each
  ray by it (PyTorch, Warp exact and realtime); without it the profile keeps its 0.127
  everywhere.
  - **Accuracy:** against a Monte Carlo at τ 0.032 and 0.32, mean errors +1.5 to −3.0 % and
    −5.7 to −10.5 % (the profile's: −3.2 to −3.8 %); docs/model.md.
- **The aerosol's type of the day.** aerosol.npy also carries GEOS-FP's share of continental
  species (sulphate, organic, black and brown carbon, nitrate against sea salt and dust), and
  the phase function mixes OPAC's continental average (Hess et al. 1998; g 0.703, a second
  table) with the maritime clean by it, per ray. `aerosol_mix=False` keeps the maritime table.
  Only the phase is mixed (provisional).
- **The land's albedo from MODIS's NBAR and its BRDF.** `download --what nbar` fetches MCD43A4
  v6.1 (Planetary Computer, no account; an overview of the COGs by HTTP ranges, ~0.19 GB a day
  for the globe) and the builders draw the land with it (the composite's texture below 500 m,
  the composite scaled to it in its gaps); GIBS's enhanced colour read dark soils ~20 % too
  bright. The renderer gives that land a RossThick-LiSparse-R shape anchored to the NBAR's
  geometry, nadir at local noon (PyTorch, Warp exact and realtime; `surface_brdf`, on by
  default with an NBAR product). v = 0.62, g = 0.19, provisional. Against GOES-18 ABI on
  2026-09-22 the clear land's median render / ABI went from 0.76 to 1.03 (red) and from 0.94
  to 1.00 (blue), on the cells the pair was fitted on; its cost is within the timing's noise.
  The BRDF is not applied on ice and snow, and the factor is held at 3 (`brdf_max`).
- **Water from a water mask.** `download --what water-mask` fetches GIBS's MODIS/SRTM water
  mask (~250 m), and the products carry each texel's shares of open water and of ice and snow
  (fractions.png; `fractions` in a tiled product's blocks). The glint is weighted by the
  water's share and the land's BRDF by the land's: coasts lose their dark fillet without glint.
  A product without the fractions falls back to the texel's colour.
- **Lakes and shallow seas.** Inland water (off the relief's ocean: `terrain` also writes
  etopo2022-30s-ocean.npy) is water with its glint and a colour of its own, the day's where
  clear; a lake's bright excess is cloud only as far as it is grey (`lake_excess_chroma`), so
  evaporation ponds and salt keep their colour. Over a sea floor shallower than 30–60 m the
  day's coloured excess (reefs, atolls, banks) is surface, not cloud.
- **Snow on high ground.** Above 4000 m, where the day's cloud retrieval sees no cloud within
  10 km, the excess over land is snow (surface), not cloud.
- **Cumulus smaller than the texel** (`subtexel_cumulus`, an `Atmosphere` setting, off by
  default; provisional).
- **`orbital-earth checksums write|verify`**: SHA-256 manifests of a data folder or a product,
  in `sha256sum`'s format (`orbital_earth.data.checksums`).
- **`validation/`**: one script per number the docs check against a tolerance, each writing
  its result with the environment that produced it (`validation/README.md`).
- `examples/validate_iss.py`: `--tiles` (render the photographs from a tiled product),
  `--supersample` and `--poses` (fixed poses instead of the search).
- `examples/benchmark.py` reports the median and the quartiles of 10 steady renders and the
  machine.
- CI: the unit tests also on Windows, with the lowest versions the requirements allow, and the
  warp backend's tests on Warp's CPU backend; a release workflow checks that
  the package builds.
- A tiled product's `index.json` may name its global product relative to the tiles' folder
  (`../globe-2026-09-22`), so a copied product still finds it.

### Changed

- **The camera look.** The ACES curve is applied to the luminance with the chromaticity kept,
  not per channel, and without the toe (`look.TOE` 0.70 → 0; `toe` remains an option). Every
  level that sets a lit scene's exposure is the former one times 0.6: `MID_GREY` 0.30 → 0.18,
  `TARGET_LEVEL` 0.8 → 0.48, `COLOUR_LEVEL` 1.3 → 0.78, the colour band's floor 1 →
  `COLOUR_FLOOR` 0.6 (new), `SEQUENCE_LEVEL` and `sequence_meter`'s `level` 2.0 → 1.2, and
  `SUN_WHITE` divided by 0.6. The night's whites were fitted again on an ISS night photograph:
  `NIGHT_WHITE` 9e-7 → 3.5e-6, `SEQUENCE_NIGHT_WHITE` 2e-6 → 7.8e-6. The glare's sources are
  split by luminance (the bloom keeps its source's colour), and the 8-bit codes carry a fixed
  triangular dither (no rings in a glare, no bands across a twilight sky).
- **Surface.** The sun glint crosses the clouds as a direct beam that keeps a forward share
  f = 0.60 of the scattering (`glint_forward_peak`), not with the diffuse two-stream
  transmission. The Cox–Munk wind is taken from 10 m to 12.5 m (× 1.03). At the terminator
  the glint and the ground fade with the refracted solar disc instead of being cut at the
  geometric horizon. The city lights are read on the Black Marble's own grid with a cubic
  B-spline, and its white city centres count as saturated.
- **Clouds.** No cirrus halo around the high clouds by default (`cirrus_halo` 0; rejected out
  of sample by Himawari-9); the veil of high clouds without an optical thickness keeps τ 0.4,
  now a build setting (`veil_thin_tau`). Over land the excess over the clear background is
  cloud as far as the excess itself is grey (`land_cloud_test` "excess"; the day's saturation
  before). Clouds moved to an instant take a smoothed velocity, each for its own pass's time;
  the tiled product's clouds are moved by whole texels (`cloud_advection` "nearest").
- **Physical constants, from their sources:** Rayleigh optical depths of Bodhaine et al.
  1999 (the power law before); ozone cross sections of Serdyuchenko et al. 2014 weighted by
  the camera's channels; the solar limb darkening per channel (u = 0.53 / 0.60 / 0.69, was
  0.6); the red airglow at ~80 R (was ~150 R); the full Moon at V = −12.73 (was −12.74); the
  ISCCP low/middle boundary at 3200 m (was 2500 m); the dust preset's albedo and asymmetry
  from Dubovik et al. 2002. The eclipse table is denser between 2000 and 100 000 km.

- **The aerosol's optics are OPAC's maritime clean (Hess et al. 1998), from Mie theory**: a
  tabulated phase function per channel (g = 0.772 at 550 nm), ω = 0.9975, Ångström 0.09,
  instead of Henyey–Greenstein of g = 0.8 with ω = 0.93. `aerosol_phase="hg"` restores the
  model before. The images change slightly (the clear-sky radiance against the Monte Carlo:
  −3.2 to −3.8 % on average, was −2.9 to −3.5 %).
- `EarthRenderer` takes `globe` and `patch` by position and the rest of its settings by keyword
  only (`EarthRenderer(globe, tiles=..., backend="warp")`): 1.0.0 accepted
  `EarthRenderer(globe, patch, "cuda")`, which now raises a `TypeError`.
- The clouds' brightness changes most for thin clouds and for oblique views, where the two-stream model departed most from DISORT; seen from the side, thick clouds come out about 5 % darker (median over a frame). `cloud_shading="two_stream"` restores the 1.0.0 shading, for ablations.
- The Sun's irradiance follows the Earth-Sun distance: the units (`k_rgb`) are set at 1 AU and
  the renderer lights the Earth and the Moon with `(1 AU / R)²` of the date
  (`orbital_earth.frames.sun_irradiance`, new; `sun_distance` in AU), 0.967 to 1.034 over the
  year. The engines' examples scale their sun by it, so the earthshine keeps its ratio to the
  Sun. On 2026-09-22 the images are 0.75 % darker than with 1.0.0.
- A camera that looks straight down gets the north up instead of an error.
- A tiled patch given up at a handover returns to the GPU memory pool.
- On native Windows the server listens on the loopback alone.
- `download`: every layer gets its `--box`; the day's aerosol is taken without the species
  GEOS-FP no longer serves (brown carbon).

### Removed

- `examples/render_view.py` (`orbital-earth render` renders a view).
- The Blender and MuJoCo 720p demo videos in `docs/media`. They are replaced by `engines_sunrise.mp4`.

## [1.0.0] - 2026-11-30

First public release:
- the PyTorch renderer;
- the global and tiled products built from NASA GIBS (VIIRS), Blue Marble, Black Marble, ETOPO, GFS winds and OSI SAF sea ice;
- the atmosphere with multiple scattering, the night side and the sea glint;
- the camera's exposure checked against 35 ISS photographs;
- the Blender, MuJoCo and Isaac Sim examples.

[2.0.0]: https://github.com/oscarbarberasaez/orbital-worlds/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/oscarbarberasaez/orbital-worlds/releases/tag/v1.0.0
