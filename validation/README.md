# Validation

One script per number the docs check against a stated tolerance (figures the docs give as
measured once, with a script of our own that is not here, say so where they are given). Each
holds its number to that tolerance, prints
`ok`/`FAIL` per check and writes `results/<name>.json`: the numbers, the tolerances, and the
environment that produced them (commit, Python, packages, GPU and driver). The JSON files in
`results/` are the last run that was committed; rerun a script to check it on your machine.
Downloads go to `cache/` (ignored by git).

    pip install -e ".[validation]"     # and ".[table]" for the cloud scripts
    python validation/geometry.py

The unit tests (`pytest`) check the same things more loosely and quickly; these scripts check
the numbers as the docs state them.

## Without data (CPU)

| Claim | Where | Script | Checks | Last result | Time |
|---|---|---|---|---|---|
| The stretched sphere gives the WGS84 ground point within 0.1 mm and its geodetic latitude within 1e-10° | docs/model.md, opening section | `geometry.py` | worst gap ≤ 1e-4 m, worst latitude ≤ 1e-10° over 100 000 rays, 200–36 000 km | 4.4e-6 m, 3.7e-11° | 20 s |
| The Sun's direction within 0.011° and distance within 8.5e-5 AU (1950–2050); ECI → ECEF within 0.0042° (1972–2050), against ERFA | orbital_worlds/frames.py | `frames_vs_erfa.py` | worst ≤ 0.011°, ≤ 1e-4 AU, ≤ 0.005° | 0.0101°, 8.5e-5 AU, 0.0042° | 1 s |
| The eclipse table follows the full model within 0.013 | docs/assets.md, Light in the Earth's units (Eclipses) | `eclipse.py` | worst ≤ 0.013 over 800 penumbra cases, 180–40 000 km | 0.00442 (with the table's altitudes denser between 2000 and 100 000 km; 0.01364 before, where the solar limb darkening per channel steepened the penumbra between the old nodes; 0.0043 over 800 other cases, seed 7) | 15 s |
| The clear-sky radiance at the top errs by −3.2 to −3.8 % on average against a Monte Carlo, 19 % at worst (OPAC maritime aerosol) | docs/model.md, Atmosphere (Higher orders) | `atmosphere_mc.py` | mean per albedo in [−3.85, −3.15] %, mean \|error\| ≤ 3.95 %, worst ≤ 19 %; the file's coefficients (and phase) = the defaults; Monte Carlo noise ≤ 0.1 % | −3.2 / −3.2 / −3.8 %; 18.9 % | 4 s |
| The day's aerosol: the profile's tables under τ × k | docs/model.md, Atmosphere (The day's aerosol) | `atmosphere_mc.py --aerosol-scale 0.25` and `2.5` | mean \|error\| per albedo and worst within the measured (k 0.25: worst 6 %; k 2.5: mean \|error\| 10.6 / 7.55 / 5.75 %, worst 29.5 %, measured again on 2026-12-19 with the final atmosphere, from 10.5 % and 29 %); noise ≤ 0.3 % | k 0.25: +1.5 / −0.9 / −3.0 %, worst 5.8 %; k 2.5: −10.5 / −7.5 / −5.7 %, worst 29.2 % | 5–10 s |
| The Monte Carlo itself | tests/data/mc_toa.json | `atmosphere_mc.py --regenerate` (runs `_mc_shell.py`) | as above, on a new run | — | ~10 min GPU (24 M photons) |
| The cloud table's solver matches MYSTIC (IPRT case A5): median 0.17 %, p95 0.53 %, worst 1.0 % | docs/model.md, Clouds (Angular reflectance) | `clouds_iprt_a5.py` | median ≤ 0.2 %, p95 ≤ 0.6 %, worst ≤ 1.1 % | 0.170 / 0.530 / 1.033 % | seconds |
| The cloud table against DISORT off its nodes: median 0.7 %, p95 4.4 %, worst 13 %; the earlier model 28 % | docs/model.md, Clouds (Angular reflectance) | `clouds_table_vs_disort.py` | median ≤ 0.75 %, p95 ≤ 4.5 %, worst ≤ 13.5 %; earlier ≥ 25 %; Mie rebuilt = the shipped phase | 0.66 / 4.41 / 13.1 %; 28.0 % | ~10 min (24 cores) |

Covered by the unit tests as stated (synthetic inputs, CPU, seconds):

| Claim | Where | Command |
|---|---|---|
| The earthshine map against a direct quadrature over the sphere: 0.5 % (Sun overhead), 1 % (five plates), the solar disc left out, night lights 1 % | docs/model.md, Earthshine | `pytest tests/test_render.py -k environment_map` |
| The sunlight table against the integral (3e-3) | docs/model.md, Computation | `pytest tests/test_atmosphere.py -k sunlight_table` |
| Images repeat across machines: CPU renders of five views against stored references, torch within 1.1e-4 at worst (4.5e-6 mean) and Warp within 6.3e-4 (8.1e-5) of the peak; measured 3.7e-5 and 2.1e-4 | docs/model.md, Declared approximations | `pytest tests/test_reference_images.py` |

## With the data of 2026-09-22 (GPU)

These need the global product (and the tiled one), passed as `--globe` / `--tiles` or
`ORBITAL_WORLDS_GLOBE`. The data are public (NASA, NOAA, EUMETSAT OSI SAF) and are built with
`orbital-worlds download`, `clear`, `terrain` and `globe` (and `tiles`); their SHA-256 manifests are in docs/data.md.

| Claim | Where | Script | Last result |
|---|---|---|---|
| warp `exact` against PyTorch: relative p99 < 1e-3 | README, Backends and quality tiers | `exact_vs_torch.py` | on 2026-12-21, 2.0.0's products (docs/data.md): global views p99 1.4–6.3e-4; tiled product 7.7e-4 (day), 7.5e-4 (a prefetched patch), 1.6e-4 (night); the hash jitter the same whatever the calls. (On 2026-12-19's products: 1.4–6.2e-4, 5.0e-4, 5.9e-4, 1.5e-4. It failed at 3.9e-3 and 7.2e-3 on the tiled product from d20fa04 to e43255f: a coarse bound of the patch's cloud tops in the exact tier) |
| `realtime` against PyTorch on 26 stills and clips: the strictest tier | README, Backends and quality tiers | `realtime_quality.py` | 26/26 on 2026-12-21 against a reference set made that day on 2.0.0's products (`--generate`, 2 seeds, ~6 min); worst PSNR 39.3 dB (the dusk terminator on the tiled product, within that item's seed floor). A set made before 2.0 needs `--renderer-kwargs '{"atmosphere": {"cloud_shading": "two_stream"}}'` |
| Half resolution (scale 0.75 and 0.5) | docs/model.md, Computation; README, Usage | `half_resolution.py` | on 2026-12-21, 2.0.0's products: 0.4–1.1 % per pixel at 0.75 (0.09–0.23 % over 4 × 4 blocks), 0.7–1.9 % at 0.5 (0.22–0.50 %), the night the most; the limb 2.7 % and 4.3 %; 1.7 × and 3.1 × faster. On 2026-12-19's products 0.3–0.9 % and 0.6–1.7 % (0.07–0.19 % and 0.16–0.43 %): the bounds moved with the new products (the docs corrected before that from 0.3–0.6 %, 0.6–1.4 % and 4 ×) |
| Exposure against 35 ISS photographs (NASA, public) | docs/model.md, Camera look (Validation against ISS photographs) | `iss_exposure.py` | on 2026-12-21, 2.0.0's product built at 11:17 (docs/data.md), the poses fixed in `iss_poses.json`: one response γ 0.83 (18 % grey at E 8.06), offsets' sd 0.127 stops, held out 0.19, 18 % grey −0.933 stops from the standard's. On 2026-12-19's product γ 0.882, 0.128 / 0.187 and −0.912: the slope follows the render's contrast, the spreads did not move (searching the poses again, `--search-poses`, lands the Levant's hazy frames up to 8.5° away and gives 0.149 / 0.227; the earlier figures, γ 0.74, 0.17 / 0.24 stops and −1.0 stop, were measured on a product of 2026-12-17 that no longer exists) |
| Cloud advection against NOAA-20 | docs/model.md, Clouds (Motion) | `advection.py` | on 2026-12-21, 2.0.0's global product: 339 tiles, error 8.6 km with the default smoothing (5.4 km raw, 23 km with a zonal-mean wind) against a 26.5 km observed shift; after 9 h, 17.5–28 % of the cloud folded raw and 0.4–1.3 % smoothed (on 2026-12-19's product the least folded was 17.4 %; the docs corrected before from an earlier product's 7.1/5.0/21 km) |

## Measured, not checked here

Speeds (frames a second, ms a frame), memory, and the earthshine each engine receives depend on
the machine and the engines installed; the docs give them with the machine (RTX 5080,
i7-14700KF) and the date. `examples/benchmark.py` measures the renderer;
`examples/{blender,mujoco,isaac}_render_target.py --check-earthshine` (Isaac writes
`earthshine_check` into `run.json`) the earthshine per engine.
