# Data

The repository holds no data. The tools of `orbital_worlds.data` download public inputs for a
date of your choice and build products from them:

- the **global product**: the whole Earth at ~2.6 km, the renderer's background everywhere;
- the **tiled product**: the whole Earth at the imagery's full ~490 m, in blocks on disk that
  the renderer loads around each view (a moving camera, a whole orbit);
- **patches**: regional products at up to ~490 m, built for the ground a fixed set of cameras
  sees (a smaller download and build than the tiled product when the cameras stay put).

## Sources and licences

| Input | Source | Used for | Licence and attribution |
|---|---|---|---|
| VIIRS Corrected Reflectance true colour, NOAA-21, NOAA-20, S-NPP (daily, GIBS level 7, ~490 m; from each satellite's VIIRS L1B products, whose DOIs are in `references.bib`) | NASA EOSDIS GIBS (WMTS EPSG:4326) | clouds of the day; seams merged from the three satellites | NASA open data; GIBS asks for: "We acknowledge the use of imagery provided by services from NASA's Global Imagery Browse Services (GIBS), part of NASA's Earth Science Data and Information System (ESDIS)." |
| VIIRS true colour of the days around the date (one satellite) | NASA EOSDIS GIBS | clear-sky composite: the land surface without clouds | as above |
| Blue Marble Next Generation (static, level 7) | NASA EOSDIS GIBS / NASA Earth Observatory | land and water masks, surface where the composite has no clear day | NASA open data; acknowledge NASA Earth Observatory (R. Stöckli et al., 2005 technical report) |
| Water Mask (MODIS/SRTM), GIBS's static layer `MODIS_Water_Mask` ("250m" set, level 8, ~245 m; PNG with a palette, ~150 MB for the globe) | NASA EOSDIS GIBS | the water's class and its share of each texel: coasts, lakes (the Blue Marble's colour misses most small ones) | NASA open data, as for GIBS above (the mask's own paper, Carroll et al. 2009 on MOD44W, not read: its version and date here are GIBS's description only) |
| VIIRS NOAA-20 Cloud Top Height and Cloud Optical Thickness (daily, level 6 of the "1km" set; CLDPROP_L2_VIIRS_NOAA20, doi:10.5067/VIIRS/CLDPROP_L2_VIIRS_NOAA20.011) | NASA EOSDIS GIBS | cirrus veil, texture of the cloud decks, glint test | NASA open data, as above |
| ETOPO 2022 30 arc-second surface elevation (GeoTIFF, ~1.6 GB) | NOAA NCEI | relief shading of the land; inland water | CC0-1.0 (public domain dedication); cite doi:10.25921/fd45-gt74 |
| Two-line elements of NOAA-21, NOAA-20 and S-NPP | CelesTrak | the seams between the passes of a daily mosaic | CelesTrak Usage Policy (https://celestrak.org/usage-policy.php; data from the US Space Force catalogue) |
| MODIS Terra Sea Ice extent (GIBS's daily layer of the MOD29 L2 swaths, doi:10.5067/MODIS/MOD29.061; level 4, ~4 km) | NASA EOSDIS GIBS | sea ice seen under a clear sky: surface, not cloud; its reflectance on the day (within 100 km of ice in the OSI SAF analysis, when downloaded) | NASA open data, as above |
| OSI SAF sea-ice concentration OSI-401-d (daily, 10 km polar stereographic NetCDF, ~17 MB a day) | EUMETSAT OSI SAF (thredds.met.no) | sea ice under the clouds (passive microwaves) | CC BY 4.0; acknowledge "EUMETSAT OSI SAF", doi:10.15770/EUM_SAF_OSI_NRT_2004 (OSI SAF flags this SSMIS product's inputs as unstable and recommends the AMSR2 one, OSI-408-a) |
| NOAA GFS analyses, 1°, u, v and geopotential height at 925–150 hPa and the wind 10 m above the ground, every 6 h around the date (byte ranges of the GRIB2 files, ~16 MB a day; no DOI: NCEI DSI 6174) | NOAA Open Data Dissemination on AWS (noaa-gfs-bdp-pds) | the wind that moves the clouds to a product's instant (`data.winds`, `data.advect`); the sea's roughness for the sun glint (wind10.npy) | NOAA open data; acknowledge "NOAA Global Forecast System"; decoding needs `eccodes` |
| NASA GMAO GEOS-FP, 3-hourly means of the aerosol diagnostics (collection `tavg3_2d_aer_Nx`, 0.25° × 0.3125°): the total aerosol optical depth at 550 nm (`TOTEXTTAU`), its Ångström exponent 470–870 nm (`TOTANGSTR`) and the optical depths of sea salt, dust, sulphate, organic, black and brown carbon and nitrate (`SSEXTTAU`, `DUEXTTAU`, `SUEXTTAU`, `OCEXTTAU`, `BCEXTTAU`, `BREXTTAU`, `NIEXTTAU`; those of them the aggregate serves: since 2026-12-19 it no longer serves `BREXTTAU`, and the share is taken without it), the mean nearest the product's instant (eight or nine fields: ~27 MB fetched, 6 MB kept) | NASA NCCS OPeNDAP (`opendap.nccs.nasa.gov/dods/GEOS-5/fp/0.25_deg/assim/tavg3_2d_aer_Nx`, no account; one aggregate, from 2017-12-01 on 2026-12-19) | the air's aerosol of the day: each ray's profile scaled by the optical depth where it goes and its phase mixed by the share of continental species (`data.aerosol`, aerosol.npy) | NASA open data; keep the attribution "NASA GMAO, GEOS-FP" |
| OPAC 4.0, the optical properties of aerosol components (Hess et al. 1998; Zenodo doi:10.5281/zenodo.7275005, `opac_40b.zip`, 1 MB) | Zenodo | the aerosol's Mie phase function, single-scattering albedo and Ångström exponent (the maritime clean and continental average types; `data/aerosol_table.py` builds `orbital_worlds/aerosol_table.json`, which ships with the package) | public domain (the Zenodo record's licence: "other-pd"); cite Hess, Koepke and Schult 1998, BAMS 79, 831–844 |
| MODIS MCD43A4 v6.1 Nadir BRDF-Adjusted Reflectance (daily, 16-day window centred on the date; bands 1, 4, 3 and their mandatory quality; doi:10.5067/MODIS/MCD43A4.061), read at an overview of its cloud-optimised GeoTIFFs: 600 px a sinusoidal tile (1.85 km, ~0.19 GB a day for the globe) or 1200 (926 m) | Microsoft Planetary Computer, collection `modis-43A4-061` (an anonymous SAS token, no account) | the land's albedo (`data.nbar`) and, in the renderer, the anchor of its BRDF | NASA open data; acknowledge NASA LP DAAC (Schaaf and Wang, MCD43A4 v061) |
| VIIRS Black Marble 2016 (annual night lights, level 5, ~100 MB; Román et al. 2018) | NASA EOSDIS GIBS / NASA Black Marble | city lights of the night side (lights.png, on the layer's own 20480 × 10240 grid) | NASA open data; acknowledge NASA Black Marble |
| VIIRS S-NPP Day/Night Band at-sensor radiance (one moonless night, level 5, ~6 MB; VNP46A1_NRT, doi:10.5067/VIIRS/VNP46A1_NRT.002) | NASA EOSDIS GIBS | calibration of the Black Marble's visualisation in nW cm⁻² sr⁻¹ (`data.lights.calibrate`) | NASA open data, as above |

NASA's and NOAA's data are free to use. Keep the attributions with images or products made from
them. BibTeX entries for these products (and for the methods of `model.md`) are in
[`references.bib`](references.bib).

## Layout

    <root>/gibs/<layer>/<date>/<level>/<row>_<col>.jpg|png    GIBS tiles (static layers: <date> "static";
                                                                the water mask at level 8)
    <root>/gibs/colormaps/<name>.xml                           colormaps of the cloud retrievals
    <root>/clear/<layer>/<first>_<last>/                        clear-sky composite
    <root>/etopo/etopo2022-30s-surface.npy                      relief (decoded)
    <root>/etopo/etopo2022-30s-ocean.npy                        its ocean (seas against lakes)
    <root>/tle/<SATELLITE>.txt                                  two-line elements
    <root>/geosfp/aer-<YYYYMMDD_HHMM>.npz                       GEOS-FP aerosol, one 3-hourly mean
    <root>/mcd43a4/<date>/<px>/hHHvVV.npz                       MODIS NBAR of the date, one overview
                                                                (index.json, SHA256SUMS)

## Getting the inputs for a date

The `download` command prints the number of tiles and an estimate of the size, then asks
before it starts. A whole day of one VIIRS satellite is ~460 MB. A month of days for the
clear composite is ~14 GB.

    orbital-worlds download --data D:/earth --date 2026-09-22
    orbital-worlds clear    --data D:/earth --date 2026-09-22
    orbital-worlds terrain  --data D:/earth

`--what` selects the inputs
(`viirs,bluemarble,water-mask,cloudprops,sea-ice,sea-ice-conc,night-lights,clear-days,etopo,tle,winds,aerosol,nbar`),
`--box` restricts the tiles to a region (lat_min lat_max lon_min lon_max), and `--clear-span`
sets the days of the composite (default: the calendar month of the date). `--at UTC` adds, with
`viirs`, the strip of the next or the previous day that a render at that instant needs (below);
`aerosol` needs it: the GEOS-FP mean nearest that instant (3-hourly, centred at 01:30, 04:30, …
UTC), which `globe --at` writes into the product as aerosol.npy. A product without it (built
before, or without `--at`) renders with the model's aerosol profile everywhere (optical depth
0.127 at 550 nm). `nbar` fetches MCD43A4's product centred on the date (AYYYYDDD, out ~9 days
after it), at the overviews of `--nbar-px` (600 by default; 1200 for the tiled product): the
COGs' headers and that overview's tiles by HTTP ranges, 315 tiles in a minute on 2026-12-18;
the folder gets its own SHA256SUMS. `globe`, `tiles`, `patch` and `scene-patch` use it when
it is there, each the coarsest overview no coarser than its texel; a product built without it
keeps the GIBS albedo and renders Lambertian.

Notes:

- A daily mosaic holds at each longitude the afternoon pass (13:30 local) of that local date,
  from 1:30 UTC at +180° to 1:30 UTC of the next day at −180°: a jump of a day at the
  antimeridian. It cannot be removed, only moved: `globe --at UTC` (and `download --at UTC`)
  takes the next day's mosaic east of the longitude where it is 1:30 local at that instant (or
  the previous day's west of it), so each longitude shows the pass nearest the render and the
  jump falls on the night side (`seams.day_seam`). For a render at 22:20 UTC on the date: the
  next day east of 47.5° E, ~170 MB a satellite.
  The jump stays at that longitude while the Sun goes on (15° an hour): it is in the dark from
  ~7.5 h before the instant to ~4.5 h after it (the equator), and by day outside that span. For
  a simulation that lasts hours, build the product for the instant 1.5 h after its middle; one
  product covers ~12 h at most.
- CelesTrak serves current elements. The ground tracks of these sun-synchronous satellites hold
  to a few km over weeks, so recent elements serve for a date a few weeks back. For older dates,
  use elements of that epoch.
- The polar night and the gaps between swaths are black in a daily mosaic. There the clouds
  are missing and the surface comes from the composite and the Blue Marble.

## Freezing a date's data

NASA GIBS serves its mosaics live and CelesTrak only the current elements, so the same
`download` on another day may fetch other bytes. A build is pinned by SHA-256 manifests (the
format of `sha256sum`; `sha256sum -c SHA256SUMS` checks one too):

    orbital-worlds checksums write  D:/earth                      # every input under --data
    orbital-worlds checksums write  D:/earth/globe-2026-09-22     # a product
    orbital-worlds checksums verify D:/earth/globe-2026-09-22     # missing / changed / extra files

The data of 2026-09-22 behind the figures of the docs:

| Folder | Files | Size | Manifest |
|---|---|---|---|
| inputs (`--data`, with GEOS-FP's means of 22:30 UTC, `geosfp/aer-20260922_2230.npz`, sha256 `07eb875c5639ec03968dae5bb59e7bd429d64fe8be86cbca32fa861ce7400096`, and of 10:30 UTC, `geosfp/aer-20260922_1030.npz`, sha256 `1833f0f25062287a00adcc2ef27a019286f2419286b536b83f0e1c4ba2f7f8fb`) | 103 405 | 7 GB | `SHA256SUMS` in the folder (its sha256 `4f01da2dd5087bb99ab20117bbaeccd86e7273f7b3500d3d301de6619da71192`) |
| global product (`globe --at 2026-09-22T22:20:00Z`, with aerosol.npy, the NBAR land, the water and ice fractions and the night lights on the Black Marble's grid; built 2026-12-21) | 11 | 320 MB | `SHA256SUMS` in the folder (its sha256 `76665d7fabf224cf9d139c669dd566c42eb8b9a34f9e6a97874496d66b37ecff`) |
| global product at the ISS photographs' time (`globe --at 2026-09-22T11:17:00Z`; built 2026-12-20) | 11 | 318 MB | `SHA256SUMS` in the folder (its sha256 `aa12ba3d3f13a62754464041be49812a59e6df9e8d9803373949c50105e87698`) |
| tiled product (from the global product of 22:20, with the water fractions and an optional cirrus halo, τ0 0.06 and 25 km, that renders ignore by default; built 2026-12-21) | 3 203 | 17.6 GB | `SHA256SUMS` in the folder (its sha256 `b7ab74fc8b8604fcc1da5cd3b23133a0780348f3034dfcc1a223dec679d1ce6c`) |
| [release v2.0.0](https://github.com/oscarbarberasaez/orbital-worlds/releases/tag/v2.0.0) `globe-2026-09-22.zip` (the global product of 22:20, built by this version) | 1 | 302 MB | sha256 `0a58b180059365767bed0441557f5aa21f4e2811311d976b113424755ca48335` |
| [release v2.0.0](https://github.com/oscarbarberasaez/orbital-worlds/releases/tag/v2.0.0) `globe-2026-09-22T1117.zip` (the global product of 11:17, for `validation/iss_exposure.py`) | 1 | 299 MB | sha256 `54e571625f37f4eea494e0919649e28a77bcb50e86096b052891a939ce2bc0fc` |
| [release v1.0.0](https://github.com/oscarbarberasaez/orbital-worlds/releases/tag/v1.0.0) `globe-2026-09-22.zip` | 1 | 282 MB | sha256 `fef87a456a0041fbe6442e6184124d09b04d6626b9d077c41acc34f663a44b2a` |

The release's archives hold the two global products above with an `ATTRIBUTION.txt` and with
the builder's folders in `globe.json` written as `<data>`, so their manifests differ from the
folders' (sha256 `eb21fa534bf42253a5144da8de6bf4a57a2d9304f8a8259e10a7ccdc17cea50a` for 22:20
and `44e48988f48178cbb71de3351657d4fa190c5404136782463f2426190d9bf552` for 11:17). The tiled
product is not published: build it with `orbital-worlds tiles` (below).

The release v2.0.0's global product is the one to start from. The release v1.0.0's still
renders with this version, but it has no water fractions, no NBAR land and no aerosol of the
day: the renderer takes their fallbacks (water told by its colour, the land Lambertian with
GIBS's colour, the aerosol profile's 0.127 everywhere). Its `globe.json` shows that version
1.0.0's `orbital-worlds globe` built it from the same input folders.

## Building the products

    orbital-worlds globe --data D:/earth --date 2026-09-22 --at 2026-09-22T22:20:00Z --output D:/earth/globe-2026-09-22
    orbital-worlds tiles --data D:/earth --date 2026-09-22 --at 2026-09-22T22:20:00Z --globe D:/earth/globe-2026-09-22 --workers 6 --output D:/earth/tiles-2026-09-22
    orbital-worlds patch --data D:/earth --date 2026-09-22 --box 9 36 -175.5 -144 --output D:/earth/patch-hawaii
    orbital-worlds scene-patch --data D:/earth --date 2026-09-22 --views views.json --output D:/earth/patch-scene

| Product | Size on disk | Build (CPU) | Peak RAM |
|---|---|---|---|
| global, 15360 × 7680 (~2.6 km) | 320 MB | 9.1 min | 33 GB |
| tiled, 81920 × 40960 (~490 m) in 3200 blocks of 4.5° | 17.6 GB | 37 min (6 processes, i7-14700KF) | ~7.5 GB a process |
| patch, 7680 × 6656 (~490 m, 34° × 29°) | 620 MB | 2.3 min | 10 GB |

The tiled product is built in boxes of 8 × 8 GIBS tiles (18°) with a tile of margin around each
(the builders' neighbourhood operations see the same ground on both sides of a box's edge),
with the global product's fits (the mappings of the Blue Marble onto the day, the deep ocean's
and the sea ice's colours: every box agrees with its neighbours) and its wind field (the
renderer moves the clouds by it). A box takes ~40 s in one process; an interrupted build
resumes, skipping the boxes whose blocks exist. Give each process ~7.5 GB of memory.

`scene-patch` picks the box from the cameras: the ground under every 16th pixel of every view,
plus a margin of 1°. It also picks the resolution. The full ~490 m is used if the box fits in
90 Mpx; otherwise each tile is read at fewer pixels. A view of the whole disc from
geostationary orbit comes out at ~2 km.

## What the builders do

The builders undo the GIBS true-colour enhancement. They take each pixel's own cloud
reflectance against its clear background, r = (R − Rb) / (1 − Rb):

- over water, the background is a local low percentile plus the sun glint; over a sea floor
  shallower than 30 m (ETOPO's bathymetry, with `terrain`; reefs, atolls' rims, banks), grown
  by 1 km, the 90th percentile of the excess over that floor in blocks of 8 km is taken off as
  well (`shallow_depth_m`, `shallow_block_km`, `shallow_percentile`), as far as the month's
  clear days show that excess too within 1 km (over the day's background; without a composite,
  or where it is cloudy, up to `shallow_level_max`, 0.1): a reef is brighter than
  the deep sea on every day and drew a white line along each atoll's ring. On the Maldives of
  2026-08-17 (Huvadhu, 0.6° S–1.6° N) the mean own reflectance over the shallow floor went
  from 0.031 (31 % of it above the renderer's cover threshold 0.03, 10 % above 0.08, where the
  cover is whole) to 0.005 (6 % and 1.4 %), against 8 % and 1.8 % on the deep water within
  2 km; the 75th percentile left 16 % and 4.4 %, still a visible ring in the render (figures of
  the rule without the clear days' bound). A cloud crossing the reef keeps its excess over that
  level. Until 2026-12-26 nothing bounded it: a deck over the whole block was its own floor, and
  the clouds were cut along the coasts and at the 30 m line. On 2026-09-22, over the shallow
  water within 2 km of deep water under a deck, the mean own reflectance is now 0.349 off the
  Netherlands (0.009 before, 0.361 on the deep water beside it), 0.569 in the Marmara and the
  Aegean (0.010; 0.573) and, on the 23rd, 0.340 in the northern Maldives (0.034; 0.380). Where
  the deep water beside is clear, 2.4 % of the northern Maldives' shallow texels are above 0.03
  (1.0 % before, 8.3 % without the rule);
- over land, it is the clear-sky composite or the Blue Marble mapped onto the day, lifted by
  a smooth grey offset (`land_haze_max`, 0.03; the day's haze); the excess counts as cloud as
  far as it is grey (`land_cloud_test` "excess": its saturation 0.3–0.6), the earlier test of
  the day's saturation (`land_cloud_test` "day_saturation", 0.08–0.25, `land_haze_max` 0)
  kept as an option;
- over land above 4000 m with no cloud in the day's retrieval within 10 km
  (`snow_elevation_m`, `snow_clear_km`), an excess above 0.03 is snow, not cloud: it goes to
  the surface with the day's colour and to the ice-and-snow share. A recent snowfall is in
  neither the Blue Marble nor the month's composite (on the Altiplano of 2026-09-22 the
  composite saw 0.14 where the day saw 0.33), and true colour cannot tell it from a cloud;
  the retrieval's mask can (1.6 µm). Around Uyuni (20.7–19.8° S, 68.2–66.9° W) the clear land
  far from the retrieval's clouds whose own reflectance is above 0.03 went from 5.8 % to
  2.4 %: the snow caps of the volcanoes left, the cumulus of the eastern range stayed. The
  retrieval is NOAA-20's, ~50 min before NOAA-21: a cumulus born on a peak in between, 10 km
  from any other, is lost.

The clear surface they write is:

- on land, the composite or the Blue Marble; with the date's MODIS NBAR downloaded, the NBAR
  with the composite's texture below 500 m, and in its gaps the composite scaled to it by a
  gain over ~50 km (`data.nbar.albedo`; the background Rb stays the composite's);
- on water, a clear ocean shaded like the Blue Marble's shallow seas, plus, over a sea floor
  shallower than 30–60 m, the day's coloured excess (reefs, banks; docs/model.md, Shallow
  seas); on inland water its own colour (the day's where clear, else the composite's; a
  bright excess over the region's darkest lakes is cloud only as far as it is grey,
  `lake_excess_chroma`, so evaporation ponds and salt keep theirs).

With the clear surface they write each texel's shares of open water and of ice and snow
(fractions.png in a global product, R and G in 1/255; `fractions`, two channels, in a tiled
product's blocks): the water's, GIBS's water mask (~250 m; without it, the Blue Marble's
own at ~490 m) averaged over the texel, times one less the sea ice's concentration; a texel
is water where it is at least half. Inland water (off the relief's ocean: `terrain` also writes
etopo2022-30s-ocean.npy, the cells at or below sea level joined to the world ocean or in another
such region of more than 1e5 km² (the Caspian's basin alone), grown by one cell; the lakes below sea
level, the Dead Sea and the Sea of Galilee, and the lakes whose bed ETOPO gives below sea level, as
Superior or Baikal, are inland whole, where until 2026-12-19 only water above 1 m was; without that
file the builders keep the earlier rule) is water with its glint since 2026-12-20 (from 2026-12-19
drawn as land, `inland_water` "land");
the ice's, the land ice's on the rest and the sea ice's concentration on the water. The
renderer weights the glint by the first (docs/model.md, Coasts and lakes); a product without
them falls back to the texel's colour.

The sun glint is taken as background only where the satellite's geometry lets the sea glint:
the angle of the sea facet that would mirror the Sun into the satellite of the pass drawn
there, from its orbital elements, under ~14–28° (`seams.glint_tilt_grid`; on the images the
clear sea's brightness peaks at that angle 0 and falls to the background by 15–20°). Each test
is a soft step: a hard threshold on the blocks' brightness drew polygons with straight edges
across cloud decks.

Optionally, the builders also:

- merge the seams between passes from the other two VIIRS. Within 60 km of a predicted seam,
  and in the gaps between swaths, the others fill in:
  - brought to the main mosaic's brightness where both saw the ground;
  - shared out among them by preference: a satellite whose geometry shows no glint there and
    whose large-scale floor is darkest first (another's glint in a gap drew grey bands with
    straight edges); the preferences share the fill, they do not shrink it (a seam across a
    cloud deck stayed as a plate with straight edges);
  - filling less where the main mosaic sees a clear sea and they are brighter (a seam on a
    calm sea hardly shows, their glint would);
- blend the junction of two days' mosaics (the strip of another day, see above) over two
  tiles on the other day's side instead of cutting it: their clouds a day apart, a soft change
  on the night side instead of a straight line that moonlit clouds showed;
- add the relief and the cloud-retrieval maps.

The docstring of `orbital_worlds/data/patch.py` gives the details.

### Changing the builders' settings

The builders' settings named above (`veil_thin_tau`, `lake_excess_chroma`, `lake_clear`,
`inland_water`, `land_cloud_test`, `land_haze_max`, `snow_elevation_m`, `snow_clear_km`,
`shallow_depth_m`, `shallow_chroma`, `shallow_depth`, `veil_halo_tau`, ...) are the keys of
`orbital_worlds.data.patch.DEFAULTS`, with their defaults and a comment each. The command line
has no option for them. From Python, `build_globe`, `build_patch` and `build_scene_patch` take
them as keyword arguments (an unknown key raises a `TypeError`), and the product records the
settings it was built with (`settings` in globe.json or patch.json):

```python
from orbital_worlds.data.globe import build_globe
from orbital_worlds.data.layout import Inputs

inputs = Inputs("D:/earth", "2026-09-22")  # the --data folder and --date
build_globe(inputs, "D:/earth/globe-thin-veil", at="2026-09-22T22:20:00Z", veil_thin_tau=0.27)
```

`build_tiles` (`orbital-worlds tiles`) takes none: its blocks are built with `DEFAULTS` and with
the fits of the global product it is given, and its index.json does not record the settings.
To build a tiled product with other settings, change them in `DEFAULTS`
(`orbital_worlds/data/patch.py`) before building it, and build its global product with the same
ones.
