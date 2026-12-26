# The model

orbital-worlds traces one or more rays per pixel from the camera against the WGS84
ellipsoid, on the GPU with PyTorch, or with one NVIDIA Warp kernel per frame (the optional warp
backend of the README). The works cited below by author and year are in
[`references.bib`](references.bib).

The ellipsoid is rendered as the sphere of the equatorial radius a, in a space stretched by
a / b along the polar axis: the stretch maps the ellipsoid onto that sphere exactly. The
camera, its rays and the Sun's direction are carried into that space. There a point's
latitude β is the ellipsoid's parametric latitude, and the textures are read at the geodetic
latitude atan2((a / b) sin β, cos β). Path lengths, heights and cosines are distorted by at
most a / b − 1 = 0.34 % (`validation/geometry.py`: 100 000 rays from 200 km to 36 000 km,
cut with the true ellipsoid in float64, give the renderer's ground point within 0.1 mm and its
geodetic latitude within 1e-10°).
Quantities exponential in height are distorted more: the optical depth along a ray grazing the
limb is off by up to −1 % at 45° latitude and −2 % near the poles (tangent heights 20–40 km).
`shape="sphere"` renders the sphere of radius a without the stretch.

Check: under a camera 400 km above 45° N looking down with a 1° field, an edge of the texture
at 45° geodetic latitude crosses the image centre. On the sphere it falls ~0.19° (~21 km) away,
out of the image. Each ray gathers four things:

- the light of the clear surface;
- the light of the clouds, as a volume;
- the light of a two-dimensional cirrus veil;
- the scattered light of the air in front of all of them.

The global product supplies the surface and the clouds everywhere. Inside a patch's box, the
patch replaces them.

## Units

The radiance unit is set by the camera model (`radiometry.CameraModel`). A Lambertian surface of
albedo *a*, lit by the Sun at normal incidence from 1 AU and seen through no air, has
radiance *k_rgb · a*, so the solar irradiance at 1 AU is *π k_rgb*. Every output is linear in
*k_rgb*. On a given date the Sun's irradiance is *(1 AU / R)²* times that
(`frames.sun_irradiance`; R by the Astronomical Almanac's low-precision formula, 2019, p. C5,
which it gives as better than 0.0003 AU, and the direction as better than 1′, for 1950–2050):
0.967 in early July to 1.034 in early January, 0.9925 on 2026-09-22. The renderer lights the
Earth (and the Moon) with it; the engines' examples scale their sun by it.

The default camera has the linear sRGB (Rec. 709) channels of the CIE 1931 observer:
- the Sun is a 5772 K blackbody: *k_rgb* = (1.110, 0.976, 0.912), luminance 1;
- the daylight white balance is the inverse of that colour normalised to green, (0.879, 1,
  1.070). A sunlit white cloud then comes out neutral.

To match another renderer, fit *k_rgb* on a Lambertian panel rendered under the same light
(`fit_k_rgb`). The Isaac example does this.

## Surface

- **Albedo.** The clear surface of the global product (or of the patch) is read from a texture
  pyramid at the ray's ground footprint, which is band-limited. In a product built with the
  day's MODIS NBAR (`download --what nbar`; docs/data.md) the land's is MCD43A4's Nadir
  BRDF-Adjusted Reflectance (collection 6.1, bands 1, 4, 3: 645, 555, 469 nm): the reflectance
  seen from the nadir with the Sun at the local solar noon of the product's day, the centre of
  its 16-day window (the MCD43 user guide of UMass Boston, page "MCD43A4 NBAR product"). It
  replaces GIBS's enhanced true colour, whose inversion reads dark soils ~20 % (red) too bright
  at the nadir (Alberta, 2026-09-22: GIBS / VIIRS L1b 1.37, NBAR / L1b 0.99, in the
  pre-implementation study). The composite keeps the texture below 500 m
  (NBAR × clip(composite / its 500 m blur, 0.7, 1.4)) and fills the NBAR's gaps (persistent
  clouds, the quality flag above 1), scaled to the NBAR by a gain over ~50 km around them;
  permanent ice and sea ice keep their own path. The clouds' clear background stays the
  composite's, in GIBS's coding, so the cloud extraction does not change.
- **Bidirectional reflectance of the land.** With the NBAR the land is not Lambertian: its
  light is multiplied by F(θs, θv, φ) / F(0, θs,noon), F = 1 + v K_vol + g K_geo, the MODIS
  RossThick and LiSparse-R kernels (Lucht, Schaaf and Strahler 2000, sec. IV.A, eqs. 37–44,
  with h/b = 2 and b/r = 1; the MODIS ATBD v5.0, eqs. 38–44). The denominator anchors it to
  the NBAR's own geometry: at the nadir with the Sun at the local noon (θs,noon = |latitude −
  declination of the product's day|) the factor is 1, so the texture's value is reproduced
  there. Both zenith angles are held at 80° beyond it ("BRDF model results at angles larger
  than 80° should be viewed with suspicion", Lucht et al. 2000, sec. IV.B, p. 982): the factor
  keeps its 80° value towards the limb and the terminator. Applied in PyTorch and in Warp
  (exact and realtime) to the land's direct light, before the glint, not to water; the NBAR's
  gaps take it too. `Atmosphere({"surface_brdf": ...})`: `"auto"` (the default, on when the
  product carries the NBAR), `True`, `False`.
  - **Not on ice and snow, and held at 3.** The pair was fitted on snow-free land; ice, snow
    and sea ice keep their own albedo path in the product (not the NBAR) and stay Lambertian.
    Where the product has no map of them, their share is read from the albedo: its darkest
    channel over a ramp from 0.3 to 0.5 (`ice_albedo`; 97 % of Antarctica's land texels are
    above 0.4 in a global product of 2026-09-22 built during development on 2026-12-19, 0.3 % of
    the land within 55° of the equator). And the
    factor is held at most at 3 (`brdf_max`), about the largest it reaches on the geometries
    the pair was fitted on (2.9: GOES-18 at 22:20Z over 30–50° N, 100–125° W): the kernels'
    hot spot grows as 1/(μs μv) towards the limb, and with the noon reference's 0.41 at 80°
    the factor reached ~21 on the Antarctic limb. Until 2026-12-19 neither held: in the
    disk of GOES-18 at 22:20Z (the A1 comparison, 4 km cells) the Antarctic land seen at
    80–90° from the zenith had a red reflectance factor of 0.567 against ABI's 0.216 (a beige
    band on the limb); now 0.175. The class of the limb south of 60° S: median render / ABI −
    1 from +0.092 to −0.083 in the red (MAD 0.278 to 0.111), +0.057 to −0.035 in the blue;
    the limb within 60° of the equator from −0.060 to −0.069 (the hold); the clear land
    within VZA, SZA < 70° from +0.010 to +0.009, and the sea and the clouds unchanged. The
    noon reference itself keeps the 80° hold of both angles: holding it lower would break the
    anchor (the factor 1 at the NBAR's own geometry).
  - **Provisional: v = 0.62, g = 0.19**, one pair for the planet and the three channels, fitted
    on 2026-09-22 to GOES-18 ABI (five geometries) and NOAA-20 VIIRS L1b (nadir, backward and
    two forward passes) over western North America with the day's aerosol: red within ±5 % in
    leave-one-group-out cross-validation (0.953–1.044); the blue does not meet it with any
    aerosol, and takes the red's pair until it is measured on bright soils. Lucht et al.
    do not tabulate v and g per cover; a pair per land-cover class
    (forest 0.36/0.31, grass and crops 0.78/0.14) fitted better out of sample but is not
    adopted.
  - The checks: the kernels' white-sky integrals reproduce the ATBD's Table I (0.18919 and
    −1.37767 against 0.189184 and −1.377622), the factor is 1 at the nadir at noon, Warp
    matches PyTorch within 1e-4 (tests/test_brdf.py).
  - Against GOES-18 ABI (2026-09-22, 16:20–22:20 UTC, ~21 000 clear land cells of 4 km; median
    of render / ABI − 1, red C02 and blue C01): −0.24 and −0.06 on the product with the day's
    aerosol and GIBS's land (a product built during development on 2026-12-18), −0.21 and −0.08 with
    the NBAR alone, +0.03 and 0.00 with the NBAR and its BRDF (another of 2026-12-18; the red's
    spread, MAD, from 0.048 to 0.034). The clear sea does not change (+0.06 and −0.05 on both). The
    same cells and geometries the pair was fitted on: not an independent check.
  - On three hours left out of the fit, rendered on that product with the NBAR one ray a 4 km cell
    (1500 clear land cells each; the top of the atmosphere, median of render / ABI − 1): the
    red +0.01 (GOES-18 at 16:00, the Sun ahead), −0.08 (GOES-18 at 21:10, the hot spot seen
    from the west) and −0.00 (GOES-19 at 21:10), the blue +0.01, −0.04 and +0.04; the five
    fitted hours give −0.01 and −0.01 on the same path. The hot spot's deficit lies mostly over
    forest (−0.16 there, where the pair's g of 0.19 is below the forest's 0.31): one hour of one
    day, provisional; measured once with a script of our own, not in validation/.
  - Its hemispherical mean is not the NBAR's: the white-sky albedo of the factor is 0.76 at the
    equator at a vertical Sun and 1.04 with the Sun at 75°, 1.03 and 1.42 at 50° of latitude.
    The earthshine on a plate facing the Earth from 420 km changes −7 % (red) to −3 % (blue)
    over the Sahara, +1 % over Colorado and nothing over the sea (the BRDF on against off, on
    the same product; measured once with a script of our own, not in validation/).
  - Its cost is within the timing's noise: Warp at 1080p on an RTX 5080, five views, median of
    10 frames, four interleaved rounds against the same code without it on the same product:
    exact −4.1 to +1.4 %, realtime −2.8 to +2.3 %, global and tiled alike.
- **Land.** Inside a patch, the land is shaded by its relief. The ETOPO slopes give the
  cosine to the Sun; 20 % of the flat ground's light is kept as skylight.
- **Water.** Its share of each texel is the product's water fraction, from GIBS's water mask
  (Coasts and lakes, below); only a product without fractions falls back to a texel's colour,
  dark and blue. It gets a Cox–Munk sun glint: mean square slope
  0.003 + 0.00512 W for the wind speed W 12.5 m above the sea, where Cox and Munk measured it;
  the 10 m winds (GFS's, the default) are taken there by a logarithmic profile, W = 1.03 W10
  (the ratio ln(12.5/z0)/ln(10/z0) for a roughness length z0 ≈ 6 mm; ~1.02 for the open sea's
  ~0.1 mm). Until 2026-12-19 the 10 m wind was used as it is. A global product built for an
  instant (`globe --at`) with the day's GFS winds carries that instant's wind (wind10.npy,
  1° cells); otherwise W = 7 m/s everywhere. The width and the peak of the glint follow the
  local wind: at 4 m/s instead of 7 its lobe is ~20 % narrower, and the tail an oblique view
  sees 30° from the mirror direction (facets tilted 15°) is half as bright, 40° away ~5 times
  fainter.
- **Coasts and lakes.** A product built since 2026-12-19 carries each texel's shares of open
  water and of ice and snow (fractions.png; in a tiled product's blocks, `fractions`): the
  water's share is GIBS's water mask (MODIS and SRTM, ~250 m; docs/data.md) averaged over the
  texel's area, times one less the sea ice's concentration; a texel is water where that
  share is at least half. Without that mask (and in products built before 2026-12-20) it is
  the Blue Marble's own water mask at ~490 m (512 px a level-7 tile), which misses most small
  lakes: in the boreal forest north-west of Lake Superior (the level-7 tile 49.5–51.75° N,
  90–92.25° W) it marks 0.5 % water, GIBS's mask 16 %, and the photographs from the ISS
  show those lakes. Where GIBS's mask has water the Blue Marble draws as land, its shading of
  the sea is not used (the clear ocean's colour): along the Levant coast it drew a fringe of
  the land's colour, sRGB (68, 75, 58) on the texels of the water's edge, now (33, 38, 50). The
  glint is weighted by the water's share and the land's bidirectional reflectance by the land's (one
  less the two shares; ice stays Lambertian), each texel's albedo being already the area mean of the
  two colours. Before, a texel was water or not by its own blurred colour (dark and blue): along a
  coast the mixed texels, darker than the land, were taken as land and drew a dark fillet without
  glint between the bright land and the glinting sea. In a view of the Mediterranean coast at 11:17
  UTC on 2026-09-22 (on a global product built for 11:17 UTC; the camera: TODO) the 3037 pixels of
  that fillet go from sRGB (41, 66, 89) to (95, 119, 132), the sea beside them (99, 120, 144);
  across the coast in column 1600 the luminance went 85, 74, 58, 50 down to the shore and back up to
  129 at sea, now 149, 145, 139, 131, 127 falling smoothly to the sea's. A product without the map
  (built before) keeps the binary test. Clear water's colour is still the deep ocean's reflectance
  scaled to at most 0.15 (turbid shallows), now scaled as a whole: a clip per channel at 0.15
  changed its hue. Inland water (off the relief's ocean, docs/data.md) is water since 2026-12-20: it
  glints (its share of open water, as the sea's), and its colour is its own, not the Blue Marble's
  shading of the sea: the day's where the day sees it clear (its excess over the lake's clear
  background, the clear days' composite, else the day's low percentile around it, under
  `lake_clear`, 0.02 in luminance), else the composite's. Both are reflectances at the top
  of the atmosphere, with the air's path in them, which the renderer adds again: a lake's
  surface is the deep ocean's reflectance plus its excess over the region's darkest lakes
  (the 10th percentile of the lakes seen clear in blocks of `glint_block` pixels, taken as
  deep clear water, as the sea's low percentile is), and the deep ocean's where neither sees
  it clear or the excess is bright and grey (a cloud the composite kept: from `lake_clear`
  to 0.03 more in luminance, and grey from a saturation of 0.4 down to 0.2,
  `lake_excess_chroma`; a coloured excess, salt pans, evaporation ponds or sediment, stays).
  The bright excess (over 0.05 in luminance) of the boreal lakes north-west of Ontario
  (2026-08-05, NOAA-21, clouds every day) has a median saturation of 0.10 (95 % under 0.26);
  that of the Dead Sea's southern evaporation ponds and salt (2026-09-22) 0.42. Until
  2026-12-20 the test took the land's (0.3, 0.6): 53 % of the Dead Sea's bright excess (in
  luminance) went for cloud and its green ponds came out grey, (0.042, 0.045, 0.045) against
  (0.074, 0.089, 0.072) now (median surface reflectance, a test box over the Levant built
  with the tiles' fits). Now 15 % of the Dead Sea's bright excess goes for cloud (53 % before),
  and 68 % over the boreal lakes (72 % before); measured once with a script of our own, not in
  validation/. Inland water's clouds are the excess over that background (the sea's, a low
  percentile raised by the satellite's glint, is the land's brightness around a lake). The
  relief keeps its level there (the sea is flattened to 0 m). From 2026-12-19 to 2026-12-20 inland
  water was drawn as land, with the clear days' colour and no glint (`inland_water` "land" keeps
  that rule): the Dead Sea's glint, which the photographs show in sharp patches (below), was
  missing. Until 2026-12-19 water below sea level counted as sea (the rule was water above
  1 m of relief), so the Sea of Galilee and the Dead Sea were drawn as sea where the water
  mask covered them (green patches on the Sea of Galilee) and the lakes whose bed ETOPO gives
  below sea level (Superior, Baikal) were sea over their deep parts. The Caspian stays sea
  (deep, with its glint; the clear days' composite over it is grey and speckled where the
  Sun's glint was left in).
- **Shallow seas.** Over a sea floor shallower than 30 m (ETOPO; down to none at 60 m,
  `shallow_depth`) the day's excess over the water's background is the bottom seen through
  the water as far as it is coloured (its saturation from 0.25 to 0.45, `shallow_chroma`;
  clouds are grey): surface, added to the clear ocean's colour, not cloud. Not on the texels
  beside the land, where the day's coast a texel off the mask is a coloured excess too. Until
  2026-12-20 the turquoise of reefs and atolls, ~0.4–0.9 in saturation on the day over the Maldives
  (S-NPP, 2026-08-17), was taken for cloud, and the Blue Marble, dark there, gave the sea
  little of it. The excess is the top-of-atmosphere one, not divided by the air's two-way
  transmittance (~0.7–0.8 in green at these angles): the bottom comes out somewhat darker
  than it is. Over a deeper floor the excess stays cloud (a coloured haze of dust).
- **The terminator.** Neither the glint nor the ground's light is cut where the Sun crosses the
  geometric horizon (μ0 = 0): there the refracted Sun is still ~0.6° up, and the light
  transmittance T_light, read from the table built along the refracted ray, already carries
  the visible share of its disc (a linear ramp of its elevation over its diameter), which takes
  them to zero continuously ~0.85° below the geometric horizon at sea level. The ground keeps
  the geometric cosine max(μ0, 0), continuous at 0, so it fades a little early (in the last
  ~0.6° of a Sun that lights it at μ0 < 0.01); a relief slope facing the Sun is lit past the
  geometric terminator. The glint's facet geometry takes the geometric Sun (the refraction
  shifts the mirror direction by < 1°, against a slope distribution ~12° wide). Until
  2026-12-19 the glint was set to 0 at μ0 ≤ 0 and the ground's albedo too: the glint of a
  sunset view ended in a straight edge, in a sunset view over the sea with the Sun at the limb
  (its place, instant and camera: TODO) from 202 to 89 in sRGB red between rows 620 and 621
  (column 1040); now 163 to 151 (with the camera look of the same release), and the glint fades over
  ~95 km of sea beyond the old edge (`tests/test_atmosphere.py`: continuous across μ0 = 0,
  zero 1.2° below). No facet shadowing at grazing incidence is modelled, as before.
- **Light on the ground.** It is the direct beam plus the light the air scatters on downwards:
  half of the Rayleigh scattering and a fraction F = 0.84 of the aerosol's scattering (Iqbal
  1983, §7.4, eqs. 7.4.14–7.4.15, p. 178; F = 0.84 is the constant of Bird and Hulstrom's
  model, Iqbal's eq. 7.6.10, p. 190). Iqbal gives these first-pass diffuse irradiances on a
  horizontal surface linear in (1 − τ); the form exp(−(τ_abs + τ_R/2 + (1 − F) τ_sca,aer)/μ0),
  with τ_abs including the aerosol's absorption, is our own, equal to his to first order in
  τ/μ0, and leaves out the model's factor 0.79/(1 − m_a + m_a^1.02). Iqbal's F falls with the
  Sun's zenith angle (0.92 at 0°, 0.78 at 60°, 0.50 at 85°; Table 6.17.1, p. 150), and the
  half of the Rayleigh holds above ~0.5 µm (p. 148).

## Atmosphere

- **Rayleigh.** Vertical optical depths 0.0596, 0.1046 and 0.1932 at the channels' effective
  wavelengths (~620, 540 and 465 nm), scale height 8 km: those of Bodhaine et al. 1999
  (Table 3, p. 1860; dry air with 360 ppm CO₂ at sea level, 1013.25 mb and 45° latitude),
  scattering coefficients at the ground of 7.45, 13.08 and 24.15·10⁻⁶ m⁻¹. Until 2026-12-19 the
  model used the power law 0.0088 λ^−4.05 (λ in µm; Dutton et al. 1994's 0.00877 λ^−4.05 as
  Bodhaine et al. 1999, eq. 13, quote it), 2.4, 2.0 and 1.3 % higher.
- **Aerosol.** A marine boundary layer (τ ≈ 0.08 at 550 nm over 1.2 km) and a free-tropospheric
  background (+0.04 over 4 km; τ = 0.127 in all). Its optics are those of OPAC's *maritime
  clean* aerosol at 80 % relative humidity (Hess, Koepke & Schult 1998, Tables 3 and 4: water
  soluble 1500, sea salt accumulation 20 and coarse 3.2·10⁻³ cm⁻³, an external mixture, Sec. 3c and 5a;
  the Mie optics of OPAC 4.0's data files): its phase function tabulated per channel from 0° to
  180° every 0.25° (`orbital_worlds/aerosol_table.json`, made by
  `orbital_worlds/data/aerosol_table.py` from the OPAC archive, SHA-256 checked), averaged over
  each channel's band (R 590–650, G 510–570, B 440–490 nm) and normalised as the renderer reads
  it (linearly in the angle). Asymmetry g = 0.772 at 550 nm (Table 3: 0.772), single-scattering
  albedo 0.9975 (0.997), Ångström exponent 0.09 between the channels (0.08 between 0.5 and
  0.8 µm). The delta scaling below takes f = g of the table. The phase has a forward peak ~330
  times its mean and a weak back lobe (~0.5 at 180°), where Henyey–Greenstein of g = 0.8 has
  neither. `aerosol_phase="hg"` restores the model before 2026-12-18 (Henyey & Greenstein
  1941, g = 0.8, grey, ω = 0.93) to reproduce earlier results. The background gives the
  orange band of the twilight limb. `aerosol="dust"` selects mineral dust: τ ≈ 0.35 at 550 nm
  over 2 km, Ångström exponent (Ångström 1929) 0.3, single-scattering albedo 0.95 / 0.94 /
  0.92 in R / G / B and g = 0.68: the median of the three dust sites of the AERONET
  climatology (Bahrain, Solar Village, Cape Verde: Dubovik et al. 2002, Table 1, pp. 596–597)
  at 440 and 670 nm, interpolated linearly to 620 / 540 / 465 nm (until 2026-12-19: 0.97 /
  0.95 / 0.91 and g = 0.73; Eck et al. 1999 for the depth and the exponent),
  still with the Henyey–Greenstein phase (pending: a tabulated one of its own). Explicit
  settings (`aerosol_angstrom`, `aerosol_ssa`, the coefficients at the green channel) override
  the preset.
- **The day's aerosol.** A product built for an instant (`globe --at`, after
  `download --what aerosol --at`) carries the total aerosol optical depth at 550 nm of GEOS-FP
  (NASA GMAO; `tavg3_2d_aer_Nx`, TOTEXTTAU, the 3-hour mean nearest the instant, 0.25° ×
  0.3125°) as `aerosol.npy`. The renderer scales the profile along each ray by τ(lat, lon) /
  0.127, read where the ray meets the ground (or at its closest approach if it misses); without
  the map the profile's 0.127 everywhere. The sunlight reaching each point and the
  multiple-scattering table keep the profile's optical depth. Their error, measured against the
  Monte Carlo of the same atmosphere with the aerosol times k (`validation/atmosphere_mc.py
  --aerosol-scale k`, 4 M photons per view and channel, the same 54 views):

  | k (τ at 550 nm) | mean error, albedo 0 / 0.05 / 0.15 | worst |
  |---|---|---|
  | 0.25 (0.032) | +1.5 / −0.9 / −3.0 % | 5.8 % |
  | 1 (0.127) | −3.2 / −3.2 / −3.8 % | 18.9 % |
  | 2.5 (0.32) | −10.5 / −7.5 / −5.7 % | 29.2 % |

  So a clean day (τ ≈ 0.03) is as close as the profile's, and a hazy one (τ ≈ 0.3) comes out
  up to ~7 % darker than the profile's error over a dark sea (the multiple scattering of the
  extra aerosol is the profile's). The Warp backend's realtime tier keeps per frame, besides
  the air's parts, those without the aerosol and the aerosol's light without its own dimming;
  a ray takes the transmittances exactly (optical depths linear in k) and its light as the
  geometric mean of two spreads of the light over the aerosol's optical depth that are exact at
  k = 0 and 1 (`kernels.aerosol_parts`). Against the march of the same ray: within 0.5 % of
  its in-scattered light at k = 2 and 2 % at k = 4 down to the horizon (Sun at 40° and 5°);
  rays that graze the Earth on their way to space (the limb's sky) err by up to ~4 % at
  k = 1.5. Over the 64 × 48 test views of a synthetic Earth (`tests/test_fast.py`) the
  per-pixel error averages 1.4·10⁻⁴ of the pixel at k = 2 and 6·10⁻⁴ at k = 4 (2.4·10⁻⁴ and
  1.1·10⁻³ without clouds); the worst pixels, on the horizon, err by ~10 % at k = 2 (13 %
  without clouds; provisional: a better form for the limb's rays is open). Its cost, at
  1080p on an RTX 5080 (examples/benchmark.py's five views, the fastest of 40 renders, three
  runs, against the same product without the map): ~2 % of a realtime frame with the global
  product and 4 % with the tiled one; the exact tier, within 1 %.
- **The aerosol's type of the day.** Over land GEOS-FP's aerosol is mostly continental
  (sulphate and organic carbon), not maritime. The product's `aerosol.npy` carries a third
  map: the share of continental species in the optical depth at 550 nm, (SO4 + OC + BC +
  nitrate + brown carbon) / (those + sea salt + dust), from GEOS-FP's per-species optical
  depths of the same mean (SUEXTTAU, OCEXTTAU, BCEXTTAU, NIEXTTAU, BREXTTAU, SSEXTTAU,
  DUEXTTAU; since 2026-12-19 the server no longer serves BREXTTAU, and a mean fetched since
  is without brown carbon in the share, its file's `species` listing those used). A second table
  holds OPAC's *continental average* at 80 % relative humidity (Hess et al. 1998, Table 4: water
  soluble 7000, insoluble 0.4 and soot 8300 cm⁻³; at 550 nm g = 0.7035, ω = 0.925, Ångström 1.42
  between 0.5 and 0.8 µm; Table 3: 0.703, 0.925, 1.42). Each ray reads the share where it reads the
  optical depth and takes the phase function linearly between the two tables (PyTorch, Warp exact
  and realtime; `aerosol_mix=False`, or a product without the map, keeps the maritime table). Only
  the phase is mixed: the extinction's colour, the single-scattering albedo and the delta scaling's
  g stay the maritime ones (provisional: the continental average absorbs, ω 0.925 against
  0.997, so a continental haze comes out too bright; mixing them changes the sunlight's tables
  and the multiple scattering's, which are the profile's). On 2026-09-22 22:30 UTC the share
  averages 0.58 over the globe, weighted by area and optical depth.
- **Ozone.** The Chappuis band with a tent profile around 25 km: a column of 300 DU, the global
  mean of the WMO's ozone assessment (Salawitch et al. 2019, Q3), and cross sections of 3.92,
  2.90 and 0.295 × 10⁻²¹ cm² in R, G and B (vertical optical depths 0.0316, 0.0234, 0.00238):
  the 293 K cross sections of Serdyuchenko et al. 2014 (the University of Bremen's file, every
  0.01 nm) averaged over each channel's response weighted by the Sun's spectrum
  (`orbital_worlds/data/ozone.py`). The response is the camera's own, the row of the XYZ to
  linear sRGB matrix times the CIE 1931 functions, without its negative lobes, and the Sun the
  5772 K blackbody of `radiometry`; with the negative lobes the blue channel's cross section
  comes out negative (−0.13 × 10⁻²¹ cm²), as no absorber's is. Plain means over 580–680,
  500–580 and 420–500 nm are 3.37, 2.95 and 0.40 × 10⁻²¹ cm²; the model used 3.5, 2.4 and
  0.6 × 10⁻²¹ cm² (a choice of our own) until 2026-12-19.
- **Single scattering.** Each view ray takes 32 mid-point samples. The transmittance to the
  Sun is integrated in 16 samples, crowded towards the point, along the refracted ray. The
  bending is found by bisection.
- **Higher orders.** All of them come from the isotropic multiple-scattering transfer table of
  Hillaire (2020), with two refinements:
  - *the aerosol's forward peak counts as unscattered* (the similarity relation of van de
    Hulst 1974: delta scaling with f = g and an isotropic remainder; Joseph et al. 1976 give
    the general delta scaling, and take f = g² in their delta-Eddington). The table spreads
    the light of every scattering evenly over
    the sphere; an aerosol of g = 0.8 sends most of it on within ~20° of its way. So the
    higher orders scatter σ_s (1 − g) of the aerosol, and, consistently, the sunlight reaching
    each point of the march and the light on its way from it to the camera are extinguished by
    σ_t − g σ_s; so is an extended source seen through the air (the ground, clouds, city
    lights: its light scattered within a few degrees blurs it by tens of metres). The solar
    disc keeps the full extinction. Checked against a backward Monte Carlo of the same
    atmosphere seen from 420 km (written independently; Sun at 30° and 60°, views at 0–65°
    in three azimuths, ground albedo 0, 0.05 and 0.15; the generator is
    `validation/_mc_shell.py`, its results `tests/data/mc_toa.json`): the top-of-atmosphere
    radiance errs by −3.2 to −3.8 % on average whatever the albedo (3.3 to 3.9 % in absolute
    value; 19 % at worst: red, a view at 65° with a Sun at 60° behind it;
    `validation/atmosphere_mc.py`; with the Henyey–Greenstein aerosol before 2026-12-18, −2.9
    to −3.5 % and 18 %). Without the scaling the error grew over a black ground
    (the aerosol's excess offset a ground term too small) and, with the scaling in the table
    alone, the radiance came out too low by about 10 %. The table's azimuth independence and
    its coarse quadrature (24 steps per direction) remain;
  - *the second order's ground is the local one.* The table is linear in the ground's albedo,
    so its ground part is kept apart and scaled, per ray, by the albedo around where the ray
    meets the ground: the clear surface under the clouds' own reflectance r, r + (1 − r) A,
    on 0.375° cells (~40 km). Over the sea (A ≈ 0.05) the path radiance is lower and over a
    desert (A ≈ 0.3) higher than with the Earth's mean 0.15, which is kept for rays that miss
    the ground (the limb, space) and for the clouds' own lighting.
- **The Sun.** The Earth hides the solar disc gradually; the disc has a linear limb darkening
  per channel, u = 0.53, 0.60 and 0.69 in R, G and B: the u = 3 (1 − F/I) that keeps the disc's
  flux, with Neckel & Labs 1994's ratio F/I of the disc's mean to its centre's intensity
  (Table I, p. 98) interpolated to 620, 540 and 465 nm (Allen 1973, §81, gives 0.54, 0.60,
  0.71). Until 2026-12-19 it was u = 0.6 in every channel. Grazing rays are refracted, so a
  setting Sun is flattened and reddened: 0.57° at the horizon (the Astronomical Almanac adopts
  34′ = 0.567°, 2019, glossary, and its formula on p. B87 gives 34.1′ at 1010 mbar and 10 °C),
  and a ray passing at a tangent height h_t is
  bent by 2 × 0.57° × exp(−h_t / 8 km). That exponential is a choice of our own: the bending of an
  exponential atmosphere of 8 km scale height (Melbourne et al. 1994, eqs. 7.24–7.28, whose
  exact integral gives 20.23 mrad, 1.16°, at h_t = 0).

## Clouds

**Shape.** Over permanent ice and snow (land the Blue Marble draws bright and grey and the
month's clear composite also sees bright and grey; poleward of 60° the Blue Marble alone where
the composite saw too little) and over the sea ice the day's MODIS saw there are no clouds of
the data: the ice is surface. MODIS also takes some clouds at the coasts for ice: with the
microwaves' analysis its ice counts only within 100 km of ice there (`sea_ice_near_km`; a hemisphere without its file keeps
all of it). On
2026-09-22 that leaves out all it saw between 50° S and 60° N (squares of ice on the sea off
Denmark and the Netherlands, each a hole in the clouds) and keeps 99 % of it south
of 60° S and 95 % between 70 and 80° N. Elsewhere, the clouds' own reflectance *r* is the VIIRS day with
the clear background removed: r = (R − Rb)/(1 − Rb), where over the sea ice under the day's clouds
(its OSI SAF concentration c) Rb = c × the ice's reflectance + (1 − c) × the sea's. Over land
the excess is cloud as far as it is grey: its own saturation (1 − min/max of the three
channels) keeps it whole up to 0.3 and drops it from 0.6, where a brighter or a differently
coloured surface (season, geometry) gives an excess of the surface's own colour. Rb is first
lifted by a smooth grey offset, the day's 10th percentile of the excess luminance in blocks
of ~8 km, at most 0.03 (haze, dust or a background darker than the day lift whole regions;
a field of cumulus leaves clear gaps). Until 2026-12-19 the test was the saturation of the
day's own colour (0.08–0.25): a pixel 30 % covered by cumulus over sand keeps the sand's
orange (saturation ~0.3), and the fields of cumulus smaller than the 490 m pixel, as over the
Levant at 11:17 UTC on 2026-09-22, lost ~80 % of their reflectance (the 3 × 3 maximum of the
background, against misregistered edges, another ~20 %). With the tiles rebuilt so, over land
on ISS075-E-150533 (60 m pixels) the render's cloud cover (excess over the local background
> 0.25) went from 3.3 % to 12.5 % (the photograph's 12 %), the gap of the cloud field's spectrum
to the photograph's from 0.95 to 0.35 decades, and the cloudy 4 km blocks kept 81 % of the
photograph's cloud excess instead of 28 %. Over the Nile delta (ISS075-E-150524, 400 m pixels)
the cover went from 2.2 % to 3.6 % against the photograph's 1.0 % and the gap from 0.31 to
0.51 decades (the blocks kept 84 % of the excess instead of 70 %): its cumulus are smaller
than the 490 m texel, and with their reflectance kept more texels pass the threshold
(measured once with a script of our own, not in validation/). The new test also takes for cloud the
edges of salt flats when they differ from the month's composite (Salar de Uyuni's shore): the old
test did too, a little less. Late snow on high ground is not cloud since 2026-12-20: above 4000 m,
where the day's retrieval sees no cloud within 10 km, the excess is surface (docs/data.md, What the
builders do). Over the Sahel at 2026-09-22 a smooth beige excess (a dust veil) passes too: 33 % of
the clear land away from the retrieval's clouds has an own reflectance r above 0.03. Tried and left
out (2026-12-20): weighting the excess down where GEOS-FP's dust optical depth at 550 nm is above
0.15–0.3 and the excess is smooth and coloured, or raising the grey offset's cap with the
dust's optical depth. The acceptance was fixed beforehand: the Sahel's false positives halved,
and the clouds with a retrieved optical thickness losing at most 2 % of their reflectance there
and over Chott el Djerid, the Levant and the Ganges. The best weighting left 0.47 of the false
positives but took 5.8 % off the clouds (the dust lies under and between them too), the raised
cap 0.38–0.41 for 25–28 %; with the clouds' loss at most 2 % no variant did better than 0.59.
From it come:

- the coverage: a smooth step of *r* over 0.03–0.08;
- the optical depth: the τ whose reflectance, as VIIRS saw the cloud, is *r* (the table below,
  at the Sun of the satellite's 13:30 overpass at the texel's latitude and the image's day,
  averaged over the scan's view angles ±56° and the relative azimuth, weighted by luminance);
  with `cloud_shading="two_stream"` (the earlier model, kept for ablations) the two-stream
  inversion τ = 2r/((1 − g)(1 − r)), g = 0.85;
- a colour within ±5 % of grey.

Every cloud is a column with tapered top and base, standing on the day's retrieved cloud top
(VIIRS NOAA-20 Cloud Top Height) with a geometric thickness from the ISCCP classes of its top
and optical thickness (deep convection nearly to the ground, a thin cirrus 1.5 km, a low cloud
at most its top less 300 m). The ISCCP classes (Rossow & Schiffer 1999, fig. 2) split the
optical thickness at 3.6 and 23 and the top at 680 and 440 hPa (p. 2266); here the top is split
at 3200 and 6500 m, the heights of those pressures in the 1976 US standard atmosphere (3.24 and
6.51 km; 2500 m for the lower one until 2026-12-19). Tops and
thicknesses are spread over the clouds the retrieval missed and smoothed over 5 km, each texel
weighted by its cloud cover, so that a jump of the top is a slope over a few km, not a wall
(`data.patch.smooth_columns`); the global layer's maps are 4 × coarser (~10 km). Where the
product has no tops (or with `real_tops=False`), every cloud is 2 km thick with its top at 2 km,
as before. The GIBS colour scale of the retrieval stops at 12 km: higher tops (tropical towers
reach 15–17 km) are drawn at 12 km.

- on the global layer, a fractal value noise frays its coverage below the 2.6 km texel;
- inside a patch, the clouds are the data's (~490 m); optionally (`subtexel_cumulus`, off by
  default), cumulus smaller than the texel: a texel dimmer than a cumulus, r < r_c, is drawn
  as cumulus of reflectance r_c (their optical depth and colour) over a share f = c r / r_c of
  it (c the coverage), the cloud where a fractal value noise fixed on the ground (cells of
  ell, ell/2, ell/4) exceeds the threshold whose mean cover over the ground is f (tabulated,
  `patch.subtexel_table`), with a soft edge 0.08 of the noise wide. The texel's reflectance
  c r is kept in the mean over the ground, not in each texel; the cover reaches the march, the
  shadows and the ground's shade alike, in both backends; the relief keeps the texel's own.
  With `dome` > 0 each cumulus is a dome on the texel's base: its thickness scales with
  sqrt((n - t) / dome) (at least 0.1), so its edges are thin; without it the cover is a
  column of the texel's full thickness, whose lit sides brightened the views at an angle
  (render over the 4 km blocks of ISS075-E-150533 against the option off: 1.36 at ell
  200 m without dome, 1.05 / 1.01 sea / land at ell 300 m with dome 0.5).
  Measured on the ISS photographs (the power of the excess over the P10 background in
  octave bands, mean |log10| of the render's to the photograph's over 0.5–8 km; the global
  product of docs/data.md and a tiled product of 2026-09-22 rebuilt from it during development
  on 2026-12-20; measured once with a script of our own, not in validation/): at ell 300 m, r_c
  0.35, edge 0.08, dome 0.5, ISS075-E-150533 went from 0.39 / 0.50 (sea, the windows of even / odd
  index) and 0.36 / 0.35 (land) to 0.25 / 0.55 and 0.20 / 0.31; on the sea of even index the bands
  of 0.25–0.5 / 0.5–1 / 1–2 km went from -1.53 / -0.86 / -0.14 (log10) to +0.38 / +0.21 / +0.07,
  those of 2–8 km stay ~+0.3 too strong (the product's), and the median diameter of the
  clouds (D50) from 2.24 km to 1.39 km against the photograph's 0.96 km. On ISS075-E-150524,
  whose render already covers three times more than the photograph, nothing gains.
  Provisional; off by default.

Each ray marches only below the highest cloud near its path (the tops max-filtered over
~±40 km, sampled at 33 points along it), not through the shell of the world's highest cloud, so
low clouds keep the steps of a low shell where no storm stands near (`clouds._shell`).

**Motion.** A daily mosaic shows each cloud when the satellite passed over it. A global product
built for an instant (`globe --at`) moves every cloud from its pass's time to that instant
along the wind of its steering height, 400 m below its top (half the thickness for thinner
clouds; the motion vectors of high clouds, 100–600 hPa, correlate best with the wind averaged over a
layer ~30–60 hPa deep below their assigned height, Velden & Bedka 2009, §3b): backward
trajectories (midpoint rule, steps ≤ 3 h) on a ~20 km grid through the
NOAA GFS analyses (1°, 925–150 hPa, every 6 h, interpolated in time and between the levels'
geopotential heights), iterated so that each cloud is traced back to its own pass's time
(`data.advect`, `data.winds`). A cloud system moves as one: the steering heights are smoothed
over 100 km and the winds over 2° (with each texel's own height the texture tore where low and
high clouds lie side by side, and over hours the wind's small-scale shear drew it into threads,
which real clouds outlive by regenerating). Each cloud moves for its own time: the velocity
of the moves (move / time moved) is smoothed over 600 km and each texel moved by it for its
own pass's time, the pass times themselves smoothed over 150 km. Until 2026-12-20 the moves
were smoothed instead, and near a seam between swaths seen ~100 min apart they mixed in the
other swath's: north of Lake Superior at 19:31 UTC on 2026-08-05 (NOAA-21 there at 19:21,
the swath east of the seam at ~17:40) the clouds moved 21.6 km in 11 minutes (~33 m/s)
against the 7.0 km the GFS wind of their steering height, 10.4 m/s, gives (and the
validation below, which compares the raw trajectories, never saw that smoothing).
The clear surface does not move. The tiled
product's clouds are moved by whole texels (`cloud_advection` "nearest", the default): each
texel reads one source texel, its place off by at most half a texel (~250 m at level 7). Read
bilinearly at the wind's fractional shift ("bilinear", earlier) each texel averaged up to four,
and the clouds came out wider: on the cumulus of ISS075-E-150533 (22 windows of 24 km over the
sea, the photograph and the render both seen at 490 m and thresholded at the same cover) the
area-weighted median diameter went from 1.75 km by whole texels to 1.91 km bilinear (1.70 km
not moved at all; 1.51 km in the product itself, 1.18 km in the photograph), and the shape
metric's mean gap in power over 0.5–8 km from 0.50 to 0.41 decades. The mean wind of
the 45 hPa below the top (three slices in pressure, the standard atmosphere's heights), as
Velden & Bedka's layer, was tried on 2026-12-19 and left out: on the same product
(the product with the NBAR of 2026-12-18) it erred by 8.88 km smoothed and 5.50 km raw
(`validation/advection.py`) against the single height's 8.63 and 5.41 km.

Check (independent review), NOAA-21 moved to the times NOAA-20 saw the same clouds (44–56 min
later or earlier), in 339 tiles of ~250 km in six regions (tropics, mid-latitudes, the southern
jet): the observed shift has a median of 26.5 km; after the move the median vector error is
8.6 km with the default smoothing (5.4 km with each texel's own height and the raw wind,
23 km with a zonal-mean wind), at a 3.9 km test resolution, with the cloud tops of the global
product of 2026-09-22 (`validation/advection.py`; an earlier product, whose tops were mostly
the 2 km default, gave 7.1, 5.0 and 21 km). Moved 9 h, the raw field folds or tears 17.5–28 %
of the texture outside the tropics, the smoothed one 0.4–1.3 %. Hours away the
wind's own error dominates (~100–140 km at 12 h). Against displacements along the
GFS winds themselves over 12 h at 250 hPa this errs by ~100–140 km (median), where a zonal
climatology errs by ~500 km and not moving the clouds by ~750 km. Clouds do not grow, decay or
form: over more than a few hours convective clouds would be elsewhere or gone.

**Shading.** The ray marches through the cloud shell in 64 jittered steps:

- each stretch's optical depth is the column's exact one between its end heights;
- the source term decays with the self-shadowing of the transport optical depth (1 − g)τ and
  is integrated in closed form;
- it is normalised so that a thick slab reflects *C μ0*;
- the clouds get the skylight (not reddened) and the sunlight through the air above them.

The ground and the air under a cloud are shaded by the cloud's two-stream transmission.

**The sun glint under a cloud** is a mirror image of the Sun, so it is not shaded like the diffuse
ground. The two-stream transmission 2/(2 + (1 − g)τ) counts the light a cloud scatters on downwards
as transmitted; it spreads over the sky, and only a direct beam keeps the direction that makes a
reflection seen in the glint. So the glint is kept apart from the ground's lambertian light and
crosses the clouds as a beam: on the way down the Sun's column (the same column as the shadows), on
the way up to the camera the march's optical depth, with a transmittance exp(−(1 − f) τ (1/μ0 +
1/μ)). f is the share of the scattering that stays within the glint's lobe (~10–20° wide) and so
still lights it: the apparent transmission of a beam seen by a receiver of half-angle θ is exp(−k τ)
with k ≈ 1 − ω ∫₀^θ P sin θ dθ / ∫₀^π P sin θ dθ (single scattering, Shiobara and Asano 1994 as
given by Reinhardt et al. 2014, §2.5.1 eq. 9, checked there against Monte Carlo to < 5 % in k at 550
nm for a slant τ < 3 and half-angles > 0.5°; it is delta scaling's "direct" beam, which Joseph et
al. 1976, p. 2454, note includes the light scattered very nearly forward). A droplet's phase
function (Mie, r_eff 10 µm, v_eff 0.1, 0.55 µm, g = 0.864) puts 0.42 of the scattering within 2°
(the diffraction peak: half the extinction of a large sphere is diffracted, almost all of it within
a cone of half-angle ~10/x, Bohren and Huffman 1983 §4.4.3, p. 111) and 0.54 / 0.60 / 0.66 within 10
/ 15 / 20°; ice crystals 0.48–0.59 within 5° (one minus the apparent-transmission factor k of
Reinhardt et al. 2014 at 550 nm for single habits of r_eff 10–60 µm, from their supplement's
spectral table; k comes from Monte Carlo, so this inverts their eq. 9; their table 1, broadband and
for the Baum mixtures, gives 0.45–0.68), and ~g² = 0.56–0.64 at 10–20° (our own estimate: Reinhardt
et al. tabulate only up to 5°). So f = 0.60 for both (`GLINT_FORWARD_SHARE`; 1 − f from 0.34 to 0.46
over the lobe's width): provisional, single scattering. Neither f = g (0.86: everything within ~45°)
nor the delta-Eddington f = g² (0.75, ~25°) fits a lobe of 10–20°; under τ = 10 at μ0 = μ = 1 they
let through 7 % and 0.6 % of the glint, and f = 0.60 lets through 0.03 %. `glint_forward_peak` (a
key of the globe's settings) sets f; false takes the bare Beer–Lambert exp(−τ (1/μ0 + 1/μ)). Until
2026-12-19 the glint was transmitted like the diffuse light: in `tests/test_render.py` a cloud over
the mirror point under a zenith Sun let through 14 % of the clear glint; it now lets through less
than 0.3 % (10⁻⁶ with the bare law), so the glint no longer shows through thick clouds as a bright
haze. Against GOES-18 ABI (22:20Z, 0.64 µm, 4 km cells of sea that ABI's cloud mask calls cloudy,
binned by ABI's cloud optical depth and by the facet tilt that makes the glint; each render/ABI
median divided by its value far from the glint, tilt 20–40°): within 4–8° of the mirror direction, τ
2–5 (23 951 cells) is +8 % with f = 0.60, +16 % with f = g and +22 % with the diffuse transmission;
τ 5–10 (8 765), +1 %, +4 % and +11 %; within 0–4°, τ 2–5 (10 479), +9 %, +20 % and +29 %; only τ
5–10 within 4° (1 151 cells) is better with the diffuse transmission (0 %) than with f = g (−7 %) or
0.60 (−15 %). The cloud reflectance of the product was retrieved over the glint's background
assuming it reaches through diffusely (R = r + (1 − r) R_b), which is not consistent with a beam
either way; f was not fitted to these cells. Not changed: the Sun's disc seen through a cloud, and
the cirrus veil of the tiles, still take the diffuse transmission. The transmittance is delta
scaling's direct beam (Joseph et al. 1976, eq. 13, τ′ = (1 − ωf)τ with ω ≈ 1) with f set by the
glint's lobe; the higher-order table of the air uses the same scaling with f = g, van de Hulst's
(1974, eqs. 14 and 16) similarity relation, which does not fit a lobe of 10–20°.

**Angular reflectance (`cloud_shading="table"`, the default).** The march's closed form for a
uniform slab, μ0 ρm(τ, μ0, μ) with ρm = (1 + (1 − g)μ/μ0)/μ · (1 − e^(−τa))/a, a = 1/μ + (1 − g)/μ0,
has no phase function: no forward peak, no glory or cloudbow, and a thin cloud that does not
brighten at a low Sun. Each ray's cloud light is multiplied by K = I(τ̄, μ0, μ, φ)/(μ0 ρm(τ̄, μ0,
μ)), so that a uniform slab sends what a radiative-transfer solution gives for it:

- I = μ0 ρ from a table (`orbital_worlds/cloud_table.npz`, built by
  `orbital_worlds.data.cloud_table`): liquid water droplets, Mie scattering by a gamma size
  distribution (effective radius 10 µm, effective variance 0.1, as in the IPRT case A5 of Emde et
  al. 2015; Hansen & Travis 1974, eq. 2.56; water index of Hale & Querry 1973, Table I, p. 557),
  three wavelengths per camera channel; a non-absorbing slab over a black surface solved with DISORT
  (Stamnes et al. 1988; PythonicDISORT, Ho 2024, 128 streams, δ-M of Wiscombe 1977 with the TMS
  correction of Nakajima & Tanaka 1988, §2.4, eq. 15; their IMS correction, eq. 23, which
  PythonicDISORT also applies, touches only downward directions) on 27 optical depths (1/16 to 512),
  19 Sun and 19 view zenith angles and 19 relative azimuths;
- the single scattering in closed form from the phase function at 0.25°, the rest read
  quadrilinearly;
- τ̄ the column optical depth averaged over the march's steps with the light each gave (a
  uniform slab's τ; a ray grazing a deck's tops gets the deck's, not its short path's);
- μ0, μ and φ where the ray reaches the cloud.

Checks: the reference pipeline (Mie and DISORT) against MYSTIC (Mayer 2009; Emde et al. 2016)
in the IPRT case A5 (Emde et al. 2015; water cloud, τ = 5, Sun at 50°): median 0.17 %, 95th
percentile 0.53 %, worst 1.0 % (the glory;
`validation/clouds_iprt_a5.py`). The table against DISORT at 2160 geometries that are not nodes
of it: median 0.7 %, 95th percentile 4.4 %, worst 13 % (a thin cloud seen at 85°;
`validation/clouds_table_vs_disort.py`). At the same points the earlier model (two-stream
inversion and the march's closed form, the same τ) errs by a median of 28 % (80 % for τ ≤ 2,
12 % for thick clouds seen from above under a high Sun). Costs ≤ 0.4 ms of a 1920 × 1080 view
on the Warp backend (within the timing noise).

**Relief at a low Sun.** Inside a patch, a height field (r(τ) times 2 km, textured by the
retrieved optical thickness on bright decks) shades the cloud tops by their slope and casts
soft shadows along the Sun's azimuth.

**Cirrus.** The retrieval's thin high clouds form a two-dimensional ice veil at 10 km. It is
smoothed along its streaks and given synthetic filaments oriented by the data. It brightens
what lies below it and dims the sunlight on the ground.

- There is no halo around the high clouds by default (`cirrus_halo` 0, tiled products built
  with `veil_halo_tau` 0). The code keeps one as an option: optical depth τ0 exp(−d / L), d the
  distance to the nearest retrieved high cloud (top above 6.5 km), built with the tiled
  product (`data.patch.veil_halo`) and scaled by `cirrus_halo`; the tiled product of docs/data.md
  carries τ0 0.06, L 25 km, which the renderer ignores unless `cirrus_halo` is set.
- Why none: that halo was fitted to GOES-18's red band at 22:20 UTC on 2026-09-22, and the fit
  did not hold out of sample. Over clear sea in Himawari-9's band 3 at the same time (another
  satellite, another ocean), the 0.06 / 25 km halo predicts an excess reflectance factor of
  0.0091, 0.0063 and 0.0029 at 0–10, 10–25 and 25–50 km from AHI's high clouds, where AHI sees
  0.0019, 0.0006 and 0.0013; the rms against distance is 0.0009 with no halo, 0.0012 with that
  halo and 0.0084 with the τ0 0.19 / 45 km variant. The best τ0 lies near 0.01–0.03 with L
  unconstrained, indistinguishable from none, and a reanalysis of the GOES scene, with the
  render's own clear-sky background, gives an excess near 0 too; the earlier fit could not be
  reproduced.
- Fibres and frayed edges are drawn only on the cirrus, in its share of the sheet (the
  retrieval's thin high clouds and the visible cirrus texels); an optional halo stays a smooth
  sheet. The edges fray along the streaks only where the streaks' direction is coherent;
  elsewhere a thin veil fades smoothly.
- The retrieval's high clouds without an optical thickness get τ = 0.4 (`thin_tau` of
  `data.patch.veil_optical_depth`; the build setting `veil_thin_tau`). Fitted on 2026-12-20
  (measured once with a script of our own, not in validation/) against geostationary red
  reflectance (4 km cells over sea where the veil is at least 80 %
  this default and the product otherwise nearly clear, NOAA-20's pass within 20 min, the
  background's bias per geometry box taken from clear cells; the product built without moving
  its clouds, so the veil stays where NOAA-20 saw it): GOES-18 ABI band 2 at 21:40 UTC on
  2026-09-22 gives τ = 0.27 (5–95 % by bootstrap of 2° blocks 0.24–0.31, 5876 cells; the
  render's median excess over ABI +0.010 in reflectance factor at 0.4); Himawari-9 AHI band 3
  at 04:40 UTC, out of sample, 0.40 (0.35–0.48, 3113 cells; −0.005 at 0.27). The tolerance
  fixed beforehand, 0.27 ± (0.3 × 0.27 + 0.03) = 0.16–0.38, is missed, so the default stays
  0.4: the two satellites' intervals together span 0.24–0.48. 77 % of ABI's cells are cloudy
  in its own mask: the veil is a real cloud there. Over Huvadhu atoll (ISS075-E-39846 and
  39849, 2026-08-17 08:58 UTC) 82 % of the high-cloud pixels of NOAA-20's retrieval (07:47,
  70 min earlier) have none: a sheet of τ ≈ 0.34–0.40 (after the smoothing) over the
  photographs' left third, where they show at most a faint haze. Seen obliquely it is a band
  ~35 JPEG codes brighter than the sea beside it (the photographs: flat within ~5), its
  fibres, aligned along the streaks over ~100 km, drawn in perspective as straight bright
  lines fanning out like light shafts (without the veil: no band, no lines; without
  shadows or the glint's forward share: unchanged). The veil's τ times 0.4 leaves ~5 codes;
  with `veil_thin_tau` 0.27 the band (median of the left third's bottom against the sea on the
  right, the photographs' own gradient removed) goes from ~30 codes to 12–16, the lines
  remain. So the band is not thin_tau's error alone (probably the veil there thinned or moved in
  the 70 min after the retrieval; not measured).
- Until 2026-12-19 the halo was 0.3 times twice the high clouds' share within a Gaussian of
  40 km (clipped to 1): a plateau of τ = 0.3 between and around high clouds, frayed by
  the fibres, 4–5 times GOES's excess: a whitish film with fibres over clear sea
  beside every front. The veil is a function of the place, not of the patch it is computed in: its
  noises
are read at the texels' coordinates on the global grid, its filaments in eight fixed
directions mixed by the local streak direction, and every smoothing is local (no wrap at a
patch's edges, no mean over the patch). Two patches over the same ground draw the same fibres
there (tested: `test_the_cirrus_veil_is_a_function_of_the_place_not_of_the_patch`).

**Full resolution where the camera looks** (`EarthRenderer(..., tiles=...)`). With a tiled
product the renderer assembles, for each view, a patch of the blocks around the ground the
view needs at full resolution (footprints under twice the global layer's texel): a box of
4 × 4 blocks (18°) with a block of margin around it (the veil's smoothings, up to ~3°, see
real ground beyond what is drawn), the clouds moved by the product's wind field to its
instant. A new patch is assembled only when the needed ground leaves the current box, every
~100–150 s of a low orbit; `prefetch(camera, when)` assembles the next one in a thread while
frames render. The patch's share is not its box: it is 1 on the ground the current view needs
(its focus, recomputed every frame), falls to 0 over 1.5° outside it, and fades from a
footprint of the global layer's texel (2.6 km) to twice that, where the global layer is as
fine as the pixels (the patch read finer than its pixels shimmered). Both follow the camera
smoothly, so a patch replaces another with nothing changing where either is seen: the same
frame rendered with the patches before and after a switch differs in 0.0–0.1 % of its pixels
(22.7 % before these changes, the "pop" of a whole region at each switch).

## Night side

The night side has three sources of light:

- **City lights.** They come from the NASA Black Marble 2016 composite (the global product's
  `lights.png`). The composite's lights are warm white over a stylised bluish Earth, so the
  linear red less 0.6 × the blue keeps the lights and removes the ground. The composite is a
  visualisation: against the radiance the day/night band measured on a moonless night
  (2026-09-13, Europe and the United States, `data.lights.calibrate`), it saturates early, at
  ~12 nW cm⁻² sr⁻¹ (median 8, upper quartile 17; 12 % of the lit pixels, suburbs and city
  centres alike), and below that rises as v^0.5–0.85 (taken as 8 v^0.85 nW). The saturated
  value (a measurement of our own) is ~9·10⁻⁷ of the luminance of a white Lambertian panel square to
  the Sun (~350 lm W⁻¹ in the band, an estimate of our own: the band's spectral response, NOAA's,
  and measured street-lamp spectra, LICA-UCM's, give 333–451 lm W⁻¹ for high-pressure sodium and
  ~600 for 4000 K LEDs; our calculation). City centres brighter than that are lost in the composite:
  they render as plateaus. The composite draws the brightest centres white, where red less blue
  would read them dimmer than the saturated pixels; a pixel of full red is taken as saturated (those
  white pixels measure a median of 28 nW cm⁻² sr⁻¹ on the same night: still rendered at the
  plateau). The lights are seen through the clouds and the air.
  - Their grid is the composite's own (512 px a 9° tile, 20480 × 10240, ~1.95 km), and the
    calibration is applied to its own pixels, where it was measured. The renderer reads them
    with the uniform cubic B-spline (4 × 4 texels, weights ≥ 0 summing to 1, each texel's
    kernel integrating to one texel: the flux is kept; `_core.bspline_level`, Warp's
    `level_read1_bspline`), on both levels of the trilinear read; the other maps stay bilinear.
    The B-spline smooths: a lone lit texel peaks at 4/9 of its value, spread over 4 × 4 texels;
    a plateau wider than ~3 texels keeps its value.
  - Until 2026-12-19 the tiles were reduced from 512 to 384 px (the surface's 15360 × 7680
    grid, 4:3 of the composite's) by averaging their sRGB codes before the calibration, and the
    lights were read bilinearly. Seen from 420 km at night (a view of northern Italy; its instant
    and camera: TODO; ~6 pixels a texel), the bilinear read drew each texel as a square pyramid: the
    render's mean |second difference| across a texel's centre was 2.2 times that away from them (3.3
    against 1.5, sRGB luminance), with a period of three texels from the 4:3 resampling; now 1.1
    (2.3 against 2.1) and no period. Calibrating the composite's own pixels instead of averaged
    codes raises the lights' area mean by 8.9 % (the same in float and in the 8-bit maps; the
    saturated pixels, 0.2 % of the area, carry 59 % of it): the saturation's test and the
    power law are not linear, and an average of codes is not the codes' average radiance.
  - Not recovered: the plateau of the saturated pixels (the composite's, above): a city
    centre is a flat disc at the saturated radiance, its edges now smooth.
- **Moonlight.** It is a second pass of the whole model lit by the Moon. The Moon's direction and
  distance come from the Astronomical Almanac's low-precision formulae (2019, p. D22: ~0.3° in
  ecliptic longitude, 0.2 Earth radii, ~0.3 %, in distance; checked on the 2026
  lunar and solar eclipses, < 1°). Its irradiance is 2.5·10⁻⁶ of the Sun's at full Moon and mean
  distance (14.01 magnitudes fainter: Allen 1973 gives −12.73 for the Moon at opposition, §66,
  p. 144, and −26.74 for the Sun, §75; −12.74 until 2026-12-19), dimmed with the phase by
  Allen's law (§66) and with the distance squared. Its colour is slightly redder than the
  Sun's. The pass runs only when some ground in view is at night with
  the Moon up.
- **Airglow.** A layer of volume emission at 95 km (Gaussian, σ = 5 km), green (mostly the
  557.7 nm line of atomic oxygen, outside the sRGB gamut, so desaturated), with a zenith
  radiance of ~400 rayleigh of visible emission (~1.9·10⁻⁹ of the white panel; Leinert et al.
  1998, Table 13, give ~250 rayleigh for the 557.7 nm line). Integrated
  along each ray, it is ~45 times brighter at the limb (the analytic value is a unit test); a
  ray grazing the lower air sees only the near crossing of the layer, the far one being lost
  in the air. At the limb it is ~10 % of a saturated city (45 × 1.9·10⁻⁹ against the city
  lights' 9·10⁻⁷): a faint line in an exposure for the cities, a green band in one many times
  longer, as in the long exposures taken from the ISS.
  Above it, the red lines of atomic oxygen (630.0 and 636.4 nm, ~80 rayleigh: Leinert et al.
  1998, Table 13, p. 26, give 60 + 20; 9.1·10⁻¹¹ of the white panel at the zenith, ~150 rayleigh
  and 1.7·10⁻¹⁰ until 2026-12-19) in a thick layer at 250 km (σ = 40 km): a diffuse red glow
  above the green band. Its intensity varies by several times with the ionosphere; this is a
  typical value.

The automatic exposure of a night scene is set for the city lights (`look.NIGHT_WHITE`,
3.5·10⁻⁶, fitted on a night photograph, below): it never opens up further, so a moonlit night
stays dark, as a night photograph from orbit does, instead of being brought up to the
brightness of a day. A longer exposure is `to_srgb(..., exposure=k)`.

With a target in the image (`alpha`), the night's exposure also closes until the target's 99th
percentile is at 0.48 of the white (`look.TARGET_LEVEL`, as over space). A satellite in the
Earth's shadow is lit only by the night Earth, yet in a Blender frame over a moonlit night its
highlights were 9.5 times the former city lights' white (9·10⁻⁷) and it rendered as a white
block. With the present constants the same highlights are ~2.4 times the white (`NIGHT_WHITE`
3.5·10⁻⁶); exposed for them (`TARGET_LEVEL` 0.48), its faces keep their colour and the night
Earth behind it goes ~2.3 stops darker (arithmetic on the same frame's radiance, not rendered
again; 3.6 stops with the former constants). The rule
applies only when the Sun is below the horizon of the ground under the image's centre (its
cosine <= 0), so a sunlit or low-Sun ground keeps its white bit for bit. A target too faint to
raise the white (a silhouette against the night Earth) keeps the city lights' exposure.

Against an ISS photograph of north-western Europe at night (iss070e075895: 2024-01-19 21:55:29
UTC, Nikon D5, 24 mm, f/1.4, 1/30 s, ISO 16000; the catalogue's JPEG, edited in Photoshop,
decoded as sRGB), rendered in its geometry on the product of 2026-09-22 with the photograph's
instant (its Sun and Moon; the city lights are the static Black Marble, the clouds are the
product's). The Moon was 69 % lit (phase angle 68°), 44-46° up in the south-west (azimuth
240-250°) over London, Paris and Brussels. The renderer's ephemeris (`frames.moon_position`)
agrees with JPL Horizons over Paris to 0.1° in azimuth and elevation (244.9° and 45.7°) and to
0.4° in phase angle (68.6°, 68.3 % lit), and lights the scene with it. The pose is found with
the method of the daytime photographs (`examples/validate_iss.py`, which renders only by day)
adapted to the log luminance of the city lights instead of the colour, in a script of our own
that is not in validation/: the ISS 0.4° south and 1.5° east of the catalogue's nadir
(47.4° N, 8.5° E: the catalogue's point is ~120 km, some 16 s of flight, off), the focal length as
catalogued (24 mm; 3 % longer or shorter correlates worse), normalised cross-correlation 0.78
against 0.25 at the catalogue's nadir.

The statistics were fixed before measuring (and measured once with a script of our own, not
in validation/), on the display luminance of each image as it is seen
(the photograph's JPEG; the render through `camera_look`), in 8 × 8 px blocks (~4 km, twice the
2 km blur of the lights' composite) of the ground clear in both: northern France, south of the
Channel coast, clear in the photograph and outside the product's clouds, within 70 % of the
half-diagonal and 75° of the vertical (8 453 blocks). The white is the one that gives the
cities, the brightest 1 % of the blocks, the photograph's luminance (0.205 of the display's
white): 3.5·10⁻⁶ (2.2-4.2·10⁻⁶ with blocks of 4 or 16 px, other cuts of the area or the
vignetting's radius). It meets the cities; the moonlit ground does not follow. The darkest 20 %
of the blocks (the moonlit country between the towns) are 1.2 EV brighter than in the photograph
(0.0034 against 0.0015, ~11 against ~5 in 8-bit code): the ground alone would ask for 6.5·10⁻⁶,
0.9 EV darker (0.5-1.7 EV over the same variants), and one white cannot give both. The
photograph is the more contrasted: between its brightest 1 % and darkest 20 % of blocks a ratio
of 139 on the display, the render's radiance 15.5 (61 on its display). Exposed as the camera was
(EXIF, `photo_look`), the render's moonlit ground is 1.6-2.1 EV brighter and its cities 0.8-1.5
EV darker than the photograph's; the photograph's processing (unknown, edited) and the
composite's flattened cities (a 2016 composite, 2 km blur, saturated at ~12 nW cm⁻² sr⁻¹) share
that difference, and the photograph's RAW file would be needed to separate them. No city burns
(0 % of the clear ground at code 250; the photograph 0.02 %), the lit pixels are fewer (5 % of
the clear ground brighter than ten times its moonlit level, the photograph 14 %: its cities are
sharp), and the band of the limb (the airglow and the moonlit air) peaks at 0.021 of the
display's white against the photograph's 0.009, 1.2 EV brighter as the ground is. With the
former white, 9·10⁻⁷ (the city lights' saturated value, chosen with the former curve's toe,
which crushed the moonlit ground), the curve without a toe put the moonlit ground and the limb's
band 4.1 EV and the cities 1.7 EV above the photograph's. In the view of northern Italy at
night from 420 km (Night side, above), the median luminance code of the image goes from 52 with the
former white to 14 with the new one (its 95th percentile from 212 to 126), no pixel burnt either
way. The airglow's brightness against the cities cannot be checked this way: in the photograph a lit
pixel is a lamp-lit street at a few hundred metres, here an average over 2 km.

## Earthshine

`EarthRenderer.environment` traces a ray per pixel of an equirectangular map, from a point
(typically the target), through the same model, without the solar disc. Its layout is
`frames.latlong_directions`: row 0 is the zenith of the map's axes, the centre column looks
along +X and the azimuth decreases to the right.

At night the map also holds the city lights, the airglow and the Earth lit by the Moon.

Checks (unit tests), on a uniform grey Earth with no air 400 km up, against a direct quadrature
of L cos θ cos θ′ / d² over the sphere:

- the Sun over the sub-point, a plate facing the Earth: within 0.5 %;
- the Sun 45° from the zenith towards the north-east, plates facing east, west, north, south and
  down (a turned or mirrored map would swap their light): within 1 %;
- the Sun exactly on a pixel centre above the horizon: that pixel is black (no solar disc);
- at night, lights at their saturation everywhere: π L (R / (R + h))² on a plate facing the
  Earth, within 1 %.

The Isaac Sim example lights a panel facing down and each horizontal direction turned away from
the Sun with the map as a dome, against the map's irradiance. RTX's `UsdPreviewSurface` diffuse
is weighted, relative to normal incidence, by (1 − F(θ))/(1 − F0) with Schlick's F, F0 = 0.04
(measured on Isaac Sim 6.1 for roughness 0, 0.5 and 1: 0.968, 0.877, 0.615 and 0.367 at 60, 70,
80 and 85°, the formula's values to the third decimal). Under a uniform dome the panel gives
the cosine-weighted mean of that weight, 20/21: a calibration that took it for 1 left the dome
5 % too bright (a panel facing the Earth, lit near normal incidence, measured +3.5 to +5 %).
With the weight in the calibration and in the prediction: within −2.3 to +1.4 % on every face
(a mirror of the dome would change them by 25–67 % at the tested scene). An independent review
calibrated on the uniform dome seen directly (no material): the same intensity within 0.08 %,
and at normal incidence and view RTX's diffuse is exactly a/π, so k_rgb is E_sun/π in HdrColor
radiance. The residual is RTX's dome lighting: under a coloured dome a panel loses 1–4 % per
channel (the dome seen directly keeps its colour exactly), ~±3 % per channel. RTX's diffuse
weight depends on the larger of the incidence and viewing angles, w(max(θi, θv)), not on their
product (measured within 0.3 %, a little lower when both are grazing).

## Sunlight at a point in space (eclipses)

`Atmosphere.sunlight` integrates the limb-darkened solar disc over the apparent directions of
arrival at a point above the air. A direction whose line passes the Earth's centre at r_t ahead
of the point carries the light of the true direction bent towards the Earth by
2 × the horizon refraction × exp(−(r_t − R)/8 km), dimmed by the optical depth of the whole
line through the air; below the surface it is blocked. Radiance is kept along a ray, so the
flattening of the refracted disc dims it too. Full sun and the deep umbra are exact without the
integral. Checks: without air, the visible share of the disc cut by the limb (within 0.01); with
air, full sun 1.6° above the limb, a bluish phase through the ozone's Chappuis band then
reddening, light refracted into the geometric umbra, and a monotonic sunset.

## Camera look

`look.camera_look` divides by an exposure white and the white balance, then applies:

- glare: a bloom, and veiling-glare wings for the Sun;
  - its sources are split by luminance (`look.glare_parts`): the part of a pixel above the
    white is the pixel's own colour scaled by its luminance's excess over 1, and the excess
    up to `GLARE_KNEE` = 10 whites feeds the bloom, the rest the wings. A lens's glare is a
    linear spread of the image, so it keeps the colour of its source;
  - a split per channel (each channel clipped at the knee on its own) turned the bloom of
    the sunset limb, orange and far above the white, nearly neutral: in the sunset view of the
    terminator above (rows 400-470 above the Sun) the halo was a grey (mean sRGB 75, 71, 73) against
    an orange limb; it is now the limb's colour (80, 70, 67). The Sun's disc, white, has the
    same wings as before;
- 18 % vignetting in the corners;
- the ACES filmic curve (Narkowicz 2016's fit) applied to the luminance with the chromaticity
  kept (`look.tone`: x · aces(Y)/Y, Y = x · (0.2126, 0.7152, 0.0722), clipped to [0, 1]), then
  sRGB;
- 8-bit codes with a fixed triangular dither of ±1 code (`look.dither`: two uniform values
  of a hash of the pixel's index, the same in every frame and in the NumPy, torch and Warp
  looks), faded to nothing within a code of 0 and 255 so that black space and saturated
  white stay exact. A smooth gradient rounded to 8 bits draws steps: concentric rings in a
  solar glare, bands across a twilight sky. With the dither a region's mean code follows the
  gradient (a tenth of a code a pixel: column means within 0.15 code). In that sunset view's faint
  glare over space (codes 0-15) the runs of one code down a column shorten from 12.7 to
  2.5 px on average: the rings are gone, for noise of at most a code.

**The curve, since 2026-12-19.** Until then a soft toe x² / (x + 0.7) · 1.7 came first and the
ACES curve was applied to each channel, with the lit median metered to 0.30 of the white.
Against an ISS photograph of the Nile delta (ISS075-E-150524, the render at its fitted pose)
the shadows' log-log slope of display against radiance was 2.5–2.9, where the camera's is
~0.9: the toe crushed the sea, the valley and the desert's shade. Per channel the curve also
compresses the leading channel of a saturated colour most, so an orange or a blue went toward
white as it brightened. The curve is now the ACES curve on the luminance with the
chromaticity kept and no toe (`look.TOE` = 0; `toe` remains an option), and every daytime
exposure 0.6 times as bright as before. Compared side by side with the photograph that curve
was accepted (a visual judgement, not a fit).

The 0.6 is put in the levels, not in the curve: every level that sets a lit scene's exposure is
the former one times 0.6, `MID_GREY` 0.30 → 0.18, `TARGET_LEVEL` 0.8 → 0.48, `COLOUR_LEVEL` 1.3
→ 0.78 (and the band's threshold `COLOUR_FLOOR` 1 → 0.6), `SEQUENCE_LEVEL` and
`sequence_meter`'s level 2.0 → 1.2, and `SUN_WHITE` over 0.6. Each rule of the automatic
exposure (metered, capped, the target's, the twilight's, a sequence's) then gives a white 1/0.6
times the former, and the rules meet where they met (a live dawn's exposure still only rises).
The glare's threshold (the white, `GLARE_KNEE`) is unchanged; the night's whites (`NIGHT_WHITE`,
`SEQUENCE_NIGHT_WHITE`) were fitted again on the night photograph with the new curve, 3.9 times
the former (see Night side). On the photograph's render the new look and the accepted one (the
former automatic white times 1/0.6, the curve on the luminance, with the same vignetting) have
the same median code (136.3), no pixel more than one code apart.

The automatic exposure (`look.earth_white`) works as follows:

- it meters the median of the lit background to 0.18 of the white (`look.MID_GREY`);
- it is capped at 1.45 times a white proportional to the Sun's cosine at the ground, so a
  sunlit overcast stays white;
- it is spared for a wide band of saturated colour (twilight);
- at night it never opens beyond the city lights' white (`look.NIGHT_WHITE`), nor beyond the
  target's 99th percentile at 0.48 of the white.

The white balance is by default "daylight", so sunlit clouds come out neutral white.
`CameraModel(white_balance="auto")` balances each image instead, as a camera's automatic white
balance does: the median colour of the lit background (its brightest 70 %, the target left
out) becomes neutral. It is closer to astronauts' photographs of hazy, oblique views. In those
views Rayleigh path radiance is up to ~2/3 of the blue light, and a camera on automatic
balance removes most of that cast. The price is that clouds are no longer exactly white.

**Sequences** (`look.plan_exposure`, `look.sequence_meter`, `examples/render_orbit.py`).
A video's exposure is planned over the whole sequence from a fast metering pass of every frame
(metered on the WGS84 ground alone: the limb's glow and a rising Sun do not set it), not
followed frame after frame: the whites' log2 are smoothed by a centred Gaussian of 2 frames
(no lag: a camera that follows its metering left dusks black and dawns burnt). The brightest
3 % of a frame stays below 1.2 times its white, so a dusk's lit band keeps the exposure until it
is small. The night is held at a white of 7.8e-6 (moonlit clouds below the white, the cities
seen; 1.15 EV darker than a still's night of 3.5e-6, the ratio of the former 2e-6 and 9e-7
kept when the still's was fitted again on a night photograph). Between day and night the
exposure follows only part of the darkening: the whites' log2 drop *t* (0 at day, 1 at night)
is rendered as *t*^1.3 (`dusk`), so a twilight 6 EV darker than the day shows as a deepening
blue instead of noon in blue; day and night keep their exposures, with no jump.

**Live sequences** (`look.sequence_white`, `look.follow_exposure`, the server's "compose").
In a closed loop the future is unknown, so the exposure is metered frame by frame and followed.
A still's metering does not do for that: its rules switch where the terminator crosses the
image centre or the lit ground falls under 5 % of it (the night rule on, the cap on or off),
and along an orbit its white jumped by up to 4.6 EV from one frame to the next (8 EV for the
ground-only metering of `render_orbit.py`), the image going black or burnt in one frame. The
live metering is instead one continuous function of the ground, of the air seen beyond it
and of the target:

- the ground's median at `MID_GREY`, with its brightest 3 % below 1.2 times the white (as
  offline);
- by day, a band around the sunlit Earth's exposure for the *mean* Sun cosine over the ground
  seen (not the centre's): at most 1.45 times it (an overcast stays white) and at most
  `open_ev` = 1 EV more open (a dark sea is not lifted to mid-grey, so the day does not
  "breathe" with the clouds and the framing); the band fades out with the Sun's cosine as the
  still's cap does;
- the night floor of 7.8e-6 and the dusk's *t*^1.3, as offline;
- the brightest 0.5 % of the Earth and its air (the rays through the atmosphere that miss the
  ground: the limb's glow) below 1.2 times the white, up to the top of the day's band at the lowest
  Sun, a bound that falls to the band's bottom as the band fades in (so by day the band alone
  sets the exposure). Before an orbital dawn the arc of the air lit beyond the limb is already
  as bright as the day while the ground below is night: it closes the exposure step by step as
  it brightens (the night ground fades out behind it, the arc is not burnt), and the ground
  then brightens into that exposure; a dusk is the same backwards;
- a target brighter than that (its 99th percentile at 0.48 of the white) closes the exposure by
  its share of the Earth seen, all the way at a quarter of it or more (or with no Earth seen),
  as a camera's average metering counts it by its area, and only where the band has not faded
  in. A small satellite in front of the Earth then burns for the twilight (about as much as by
  day) rather than the Earth going dark when the Sun reaches it; a close one is exposed for.

So through a dawn the white only rises: the night, the arc on a black Earth, then the ground
lighting up into the day's exposure, never dark and bright again (a dusk the other way). The
exposure (log2 of the white) follows it with a time constant of max(`lag`, `lag_steps` × dt): a
camera's 0.3 s at 30 steps a second, and 6 steps (2 as it rises, so a dawn is not burnt for
long) in a time-lapse whose steps are seconds apart, where a lag of 0.3 s alone followed every
frame's content. Along the same orbit the largest change of the white between frames is
0.12 EV, at 30 steps a second 0.005 EV, the two within 0.15 EV of each other. What remains is
inherent to not knowing the future: the moonlit night ground, visible at the night's white,
fades out as the arc brightens and comes back as it sets (the image's mean before and after
the arc's stretch is higher than during it), and the arc's stretch is long at dusk (the dusk's
arc dims for ~4 minutes of orbit). `"exposure": "frame"` keeps the still's metering with the lag
alone (the behaviour before the live metering).

These constants were fitted on the geometries of International Space Station photographs:
desert, sea, overcast and twilight scenes. The automatic exposure is a convenience, an aesthetic
choice; for physical images use a camera in manual mode (below).

**A camera in manual mode** (`look.photo_look`, `EarthRenderer.to_srgb(..., settings=...)`)
renders as a camera with an exposure time t, f-number N and ISO S would: the exposure
E = L t S / N² of each pixel's luminance L (cd m⁻²; a white panel square to the Sun is
133 000 / π cd m⁻²: a round value of our own for the solar illuminance at 1 AU outside the
air; Allen 1973, §80, gives 127 000 lx, though his mean luminance of the disc gives
~134 600 lx, and the TSIS-1 spectrum, Coddington et al. 2021, weighted by the CIE V(λ) gives
134 600 lx, our calculation) through a camera response, nothing fitted to the image. The responses
are the standard output sensitivity S = 10/H_m of CIPA DC-004:2020 (§3.2 and §5.5), which follows
ISO 12232:2019 (ch. 7) ("iso": 18 % grey at E = 10/q, linear; q = 0.65 = τπ/4 for a lens
transmittance τ = 0.828, CIPA DC-004 §5.5(4) and its Explanation 4) and
the one fitted to NASA's catalogue JPEGs of ISS photographs below ("iss-catalogue-jpeg-20260922",
provisional).

**Validation against ISS photographs** (`examples/validate_iss.py`, `validate_iss_report.py`):
37 photographs of 2026-09-22, the day of the data: every one of that day taken with a focal
length up to 290 mm in daylight (Nikon Z 9, 50–290 mm, 1/640 s, f/14–22, ISO 500–640, shutter
priority; NASA's 640 px catalogue JPEGs; the other ~1470 are 400 and 1120 mm close-ups), each
from its catalogue page (time, ISS nadir, altitude, the photo centre estimated by machine
learning) and its EXIF. The camera's pose is found by matching the photo to an environment map
rendered from the ISS at that instant (the colour log(blue/red) for the region, then its edges
and the limb; for the telephotos, around the direction to the catalogue's centre, on a map of
8192 columns); the two 95 mm photographs failed (consecutive photographs of one scene gave
incompatible poses) and are left out. On the 35 others (five scenes: the Tibesti and the Nile
obliquely, the Sahara at nadir, the Nile delta and the Mediterranean, the Levant coast from
Syria, the Levant coast and the Dead Sea at 78–290 mm), each pixel's rendered luminance with
the photo's own settings, E = L t S / N², is compared with the photo's luminance (the figures
below: `validation/iss_exposure.py` on the global product of 11:17 of docs/data.md, built `--at`
11:17 UTC with this release's atmosphere and water fractions, the cameras' poses kept fixed in
`validation/iss_poses.json` (the search is fragile on the Levant's hazy frames); the figures before,
γ 0.74, 0.17 / 0.24 stops and 1.0 stop, were measured on a product of 2026-12-17 that no longer
exists):

- what it tests: the exposure's scaling with t S / N² (1.66 stops across the photographs) and,
  weakly, the radiance across scenes (the rendered luminances span only 1.6 stops);
- with one response fitted to all (log-linear, γ = 0.83, 18 % grey at E = 8.1) the photos'
  offsets have a standard deviation of 0.13 stops; each scene evaluated on a response fitted to
  the four others, 0.19 stops (from −0.31 to +0.40); two photographs of one scene at f/14 and
  f/22 differ by up to ~0.4 stops: the exposure holds to ~0.2–0.5 stops, not better;
- absolute: the fitted 18 % grey sits 0.9 stop below the standard's (CIPA DC-004 and
  ISO 12232: E = 10/q = 15.4): the catalogue JPEGs render brighter than the standard and/or the
  rendered radiance is low; JPEGs cannot tell them apart. The slope of the response (0.83 on all the
  blocks, 0.78 on the land alone) is not the sRGB-decoded JPEG's of a linear camera either: the
  camera's tone curve and the render's contrast are confounded;
- the open sea against the land beside it (`--globe`: the blocks of open water in the
  product, cloud-free in the photo, against the land blocks, through the response fitted on
  the land): in the 10 photographs that show it the render's sea, relative to its land, comes
  out brighter than the photographs' by a median of 0.41 stops (from −0.06 to +0.67): the Nile
  delta's Mediterranean as the photographs (−0.04 and −0.06, slightly darker), the Levant
  coast seen from Syria 0.46–0.67 brighter (on the earlier product of the docs, 0.15 and
  0.48). The JSON's `sea_minus_land_stops` holds the photograph's residual against the render,
  log2(photo) − log2(render), sea less land: the same figures with the opposite sign (median
  −0.41). That residual depends on the response's slope below the land's luminances, which
  JPEGs leave uncertain. The Levant coast seen from Syria lies ~20°
  from the mirror direction of the Sun, where the Cox–Munk glint of the 4 m/s GFS wind is
  bright; the photographs show none there. On the Dead Sea (facets tilted ~8° from the mirror
  direction) they show the glint in sharp patches, calm slicks dark and rough water ~3 times
  as bright as the land, where the uniform Cox–Munk sea gives the whole lake ~1.3–1.4 times
  the land's brightness: about the mean, without the patches. With the lake drawn as water
  (since 2026-12-20; ISS075-E-150533 to 150545, facets 2.5–8° from the mirror direction, GFS
  wind 4.0 m/s there) the whole lake renders at 195–230 in the JPEG codes, the photographs'
  rough patches 226–234 and their calm slicks 126–137: the product's colour of the lake is
  clear deep water (0.004, 0.009, 0.032), no glint of the satellite's in it (the day saw the
  lake dark, its own reflectance there under 0.03 on 95 % of it); the whiteness is the
  renderer's glint on a sea of one roughness. Slicks need a surface smoother than the
  renderer's limit at no wind (a slope variance of 0.003), which still glints within ~6° of
  the mirror direction;
- seen in the comparisons: the Saharan dust plume of that day is missing (the model's aerosol
  was then a background one; products built since 2026-12-18 with `--at` carry the day's
  optical depth, with the maritime optics) and its densest part was taken for a white cloud.

The exposure stays provisional. What would validate it further: scenes of other brightness
(clouds, glint, low Sun, the limb) on other days, a response fitted on some days and tested on
others, other cameras.

## Declared approximations

- The air and the cloud shell follow the ellipsoid through the stretch, so their heights
  carry its 0.34 % distortion (more on optical depths at the limb, see the top).
- Independent cloud columns; every cloud of liquid droplets of 10 µm (ice clouds and other
  sizes shaded as water), a plane-parallel slab's angular reflectance for each ray (no 3-D
  sides at a grazing view); no light from below; tops and
  thicknesses smoothed over 5 km (global maps at ~10 km); tops capped at 12 km by the GIBS
  colour scale of the retrieval;
  the cirrus are the veil at 10 km. The imagery is geolocated on the ground: a high cloud seen
  off-nadir is displaced by its height × tan(view angle) (up to ~20 km), not corrected.
- Clouds are moved by the wind to a product's instant but do not evolve; a product serves
  renders within an hour or two of that instant (render-time motion is not applied).
- The skylight on the surface arrives with the Sun's cosine; no polarisation; three colour
  channels.
- The land's BRDF (with the NBAR): one provisional (v, g) for the planet and the three
  channels; no hot spot beyond RossThick's; the skylight and the earthshine see the factor of
  the direct beam's geometry; the NBAR is a 16-day model, not the day's surface.
- The march's sample jitter is drawn per call: images are reproducible for the same batching
  (`chunk`, by default the memory plan's: the same budget on the same device).

How far an image repeats, measured on 2026-12-18 on five 64 x 48 views of a synthetic Earth
(day with clouds, the terminator, night with city lights, the limb, a tiled patch;
`tests/test_reference_images.py`), as |difference| over the view's brightest pixel, worst pixel
and mean, on one i7-14700KF (Windows 11 and Ubuntu 24.04 under WSL2):

- **The same machine, chunk and device:** bit for bit, torch and Warp, CPU and CUDA.
- **Another `chunk`:** another jitter through the clouds: 4e-2 at worst, 5e-4 mean.
- **Windows against Linux, torch on the CPU:** not bit for bit, within 3.7e-5 (1.5e-6 mean),
  the same with torch 2.9.1 on both; the jitter drawn is the same. On Windows torch 2.9.1 and
  2.11 give the same image to the bit; on Linux 2.1, 2.9.1 and 2.16 agree within 1.2e-5.
- **CPU against CUDA:** each device's generator draws its own jitter: 2.3e-2 at worst (5e-4
  mean) through the clouds, 1.5e-5 in clear air.
- **torch against Warp** (`jitter="exact"`): within 2.1e-4 (2.7e-5 mean) on the CPU and on
  CUDA; Warp's CPU backend within 5e-5 between Windows and Linux.

The test holds the CPU renders of every CI job to three times these (tests/data/references.npz,
made by `tests/data/make_references.py`, which records the commit and the versions).

## Computation

What the speed and the memory cost in accuracy (each measured on 1920 x 1080 views against the
straightforward computation):

- **The sunlight's transmittance** at each point of the march is read from a table of the
  point's height and the Sun's elevation above its geometric horizon (the atmosphere is
  spherically symmetric: nothing else enters), 256 x 1024 nodes computed exactly, dense where
  the Sun sets: within 1e-5 on average and 2.3e-3 at worst of the integral; images within
  ~1e-6. `Atmosphere({"sun_lut": False})` integrates it at every point instead.
- **Kernels.** With Triton (Linux), the march's steps, the cloud volume's steps and the
  airglow are compiled into fused kernels; the first view of a process compiles them (~15-20
  s with PyTorch's cache warm, ~45 s the first time on a machine); compiled and eager results
  differ in the last bits (a few pixels at cloud edges by up to ~1 %, where a ray's
  occupancy test flips).
- **Skipped where it cannot show:** the airglow on rays brighter than 1e-5 (the airglow
  reaches ~1e-7 at the limb: < 1 % of those pixels); the night lights in views where no ground
  has the Sun below ~3 deg of elevation (sunlit ground is ~1e4 times brighter than them; such a
  view neither reads nor loads them); the clouds' occupancy test reads a 4 times coarser maximum of
  the coverage (conservative: rays that may meet a cloud still march).
- **Float32 marches.** The cloud and air marches run in float32. The height of a point is not
  |x| − R (two radii of 6.4e6 m: ~0.5 m of rounding, ~0.02 optical depths in a thick cloud)
  but (|x|² − R²)/(|x| + R) with |x|² − R² = q + d(2b + d), q = |o|² − R² from float64 and
  b = o·r per ray: ~0.05 m. Images within 2e-5 of the float64 march, 10 % less GPU time.
- **The realtime tier's cloud march** (`quality="realtime"`, `RealtimeOptions.cloud_stride`). The
  64 steps of the exact march go from the highest cloud near the ray to the ground, many of them
  through clear air. The realtime one first looks up, along the ray and over coarse blocks, the
  lowest base and the highest top of the clouds near it, and marches only between them (to the
  ground on spans over 60 km, and where a patch fades into the global layer), in stretches of
  300 m of ground while 8 to 64 of them reach (longer ones on spans over 19 km), or 8 to 40 with
  one ray a pixel and no reuse (over 12 km), each read at its middle and, where the ray enters a
  cloud, from the entry.
  With short stretches it converges to the exact march of 2048 steps, pixel by pixel within 3 %
  of the brightest in the tests' scenes; on spans over 60 km its samples are sparse, as the exact
  march's, and a lone tower between two of them can lose its tip. The environment maps of a
  realtime renderer take it too. On an RTX 5080 at 1920 x 1080, one ray a pixel, the
  radiance's kernel and the mean error against the converged march (levels of 255):

  | View | Exact march | Realtime march |
  |---|---|---|
  | 50° from the nadir | 12.4 ms, 0.46 | 4.5 ms, 0.12 |
  | 15° from the nadir | 4.8 ms, 0.32 | 3.2 ms, 0.15 |
  | the terminator | 15.9 ms, 0.35 | 9.0 ms, 0.18 |
- **CUDA graphs** (`_core.graphed`, `EarthRenderer(cuda_graphs=...)`). The long loops of small
  kernels (the cloud march's 64 steps, the air marches' 32, the shell and occupancy samples)
  are captured once as CUDA graphs and replayed, for calls of up to ~1 M rays (the ray counts
  padded to 8–16 sizes an octave, maps read in place, the camera and the Sun copied in at each
  replay). The same images; a moving 256 × 256 camera 0.10 → 0.039 s a frame, 512 × 512 0.085
  → 0.070 s (at 1080p the GPU's work outweighs the launches). They hold ~1 GB of GPU memory:
  on by default from a 6 GB budget. A patch's box is held as tensors on the device, so a new
  patch does not recompile the kernels (it took ~35 s a patch).
- **Rays at a fraction of the resolution** (`render(..., scale=0.5)`): the view rendered with
  scale² of the rays and resampled up (bicubic). The sources are no finer than ~490 m: a 1080p
  camera at 40° from 420 km sees ~160 m a pixel, so 0.5 keeps nearly all of them. Against full
  resolution (the tiled product, 1080p from 420 km, `validation/half_resolution.py`): 0.75,
  0.4–1.1 % of luminance per pixel on average (0.09–0.2 % over 4 × 4 blocks); 0.5, 0.7–1.9 %
  (0.2–0.5 %), the oblique view and the night the most; at the limb's sharp edge 2.7 % and
  4.3 %. 1.7 × faster at 0.75 and 3.1 × at 0.5 (RTX 5080), less than the ray counts' 1.78 ×
  and 4 ×.
- **GPU memory** (`memory.plan`): within a budget, 16-bit textures; else 8-bit sRGB ones (the
  source images' own coding; mip levels requantised: luminance within 0.5 %, 0.03 % on
  average); else the global layer at 1/2 (5.2 km texels) or 1/4 (10.4 km) of its
  resolution, averaged in linear light (the clouds and the ground of the global layer then
  blur; a patch keeps its own); the rays per call fill the rest (fewer calls, faster).

## Software

The libraries the renderer, its data and its checks rest on, each with the reference its project
asks for (`references.bib`), and the version the docs' runs used: the `environment` of
`validation/results/*.json` where it records it (two environments: WSL2 Ubuntu and Windows 11),
else the version installed where the runs were made, else `pyproject.toml`'s lower bound.

| Library | Used for | Reference | Version |
|---|---|---|---|
| PyTorch | the renderer (`backend="torch"`) | Paszke et al. 2019 (`paszke2019`); PyTorch's CITATION.cff now prefers Ansel et al. 2024 (`ansel2024`) | 2.9.1 (WSL2), 2.11.0 (Windows), CUDA 12.8 |
| NVIDIA Warp | the fast renderer (`backend="warp"`, `orbital_worlds.fast`) | Macklin 2022 (`macklin2022`) | 1.19.0 (WSL2), 1.20.1 (Windows) |
| NumPy | throughout | Harris et al. 2020 (`harris2020`) | 2.5.5 |
| SciPy | the data (`data` extra) and some checks | Virtanen et al. 2020 (`virtanen2020`) | 1.18.1 |
| OpenCV | image resampling and filters | Bradski 2000 (`bradski2000`) | 5.1.0.95 (opencv-python-headless) |
| sgp4 | satellite orbits from TLEs (`data` extra) | Vallado et al. 2006 (`vallado2006`), the package Rhodes (`rhodes_sgp4`) | 2.27 (installed; not in the JSONs) |
| ecCodes | decoding GFS's GRIB2 (`data` extra) | ECMWF (`ecmwf2017eccodes`) | ≥ 2.30 (`pyproject.toml`; the version used was not recorded) |
| PyERFA / ERFA | the reference of `validation/frames_vs_erfa.py` | `vankerkwijk_pyerfa`, `tollerud_erfa` | pyerfa 2.0.1.5 (installed; not in the JSON) |
| MuJoCo | the MuJoCo examples | Todorov et al. 2012 (`todorov2012`) | 4.0.1 (installed; not in the JSONs) |
| Isaac Sim | the Isaac examples | NVIDIA (`nvidia_isaacsim`) | 6.1.0-rc.26 (installed; not in the JSONs) |
| Isaac Lab | not used by orbital-worlds (for an article that cites it beside Isaac Sim) | Mittal et al. 2025 (`mittal2025`) | — |
| miepython, PythonicDISORT | the clouds' reflectance table (`table` extra) | Prahl (`prahl2026`), Ho 2024 (`ho2024`) | 3.4.0, 2.0.3 |
