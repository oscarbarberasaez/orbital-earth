# orbital-worlds

[![Tests](https://github.com/oscarbarberasaez/orbital-worlds/actions/workflows/tests.yml/badge.svg)](https://github.com/oscarbarberasaez/orbital-worlds/actions/workflows/tests.yml)

The Earth, the Moon and Mars seen from orbit, physically based and rendered on the GPU behind
objects rendered in Blender, MuJoCo, NVIDIA Isaac Sim or any renderer that gives an RGBA image
and a camera pose (see [docs/assets.md](docs/assets.md): your satellites and simulations over the
Earth; [docs/moon.md](docs/moon.md) and [docs/mars.md](docs/mars.md): over the Moon and Mars).

Until 2.0.0 it was called orbital-earth: `import orbital_earth` and the `orbital-earth` command
still work, the import with a warning.

The Earth's parts:

- **Clouds.** The real clouds of a chosen day, from NASA VIIRS imagery, drawn as a volume:
  - self-shadowing and shadows on the ground;
  - the relief of the cloud tops at a low Sun;
  - a fibrous cirrus veil.
- **Surface.** A clear surface: a month of cloud-free VIIRS days, the Blue Marble Next
  Generation and the ETOPO relief. With the day's MODIS NBAR the land takes its reflectance
  and a RossThick-LiSparse-R bidirectional shape (its two parameters provisional). The water
  comes from the MODIS/SRTM water mask (~250 m), each texel's share of it: coasts and lakes
  with their own colour and sun glint, reefs and shoals seen through shallow water as surface,
  and fresh snow on high ground as surface, not cloud.
- **Atmosphere.** Rayleigh, aerosol and ozone, multiple scattering, the refraction of a low
  Sun, the twilight limb and the sun glint on the sea. The aerosol has OPAC's maritime Mie
  optics and, in a product built for an instant, the day's optical depth from GEOS-FP, with
  its phase mixed toward OPAC's continental by the day's share of continental species.
- **The Sun.** Its disc and its glare.
- **Camera look.** An ACES curve, a daylight white balance and an automatic exposure fitted on
  International Space Station photographs.

The renderer works in absolute radiometric units tied to the light of your scene, so the Earth
and the rendered object share one exposure. On an RTX 5080 it renders a 1080p view in
~0.2–0.6 s with PyTorch, and in ~12–29 ms with its optional NVIDIA Warp kernel, within a GPU
memory budget you choose. Behind an engine's satellite at 1080p with the native server on
Windows, SharedMemory and 1-frame pipelining, it sustains ~37–97 frames a second in
`--preset iterate` and ~34–84 in `--preset production` across MuJoCo, Blender and Isaac Sim
when the steps are given in advance, and ~26–88 and ~25–81 in a closed loop (each step waiting
for its image), by the engine and the view:
[Choosing a preset](docs/assets.md#choosing-a-preset) and
[Fastest setup](docs/assets.md#fastest-setup-native-server-sharedmemory-and-pipelining).

[![A whole low orbit in one minute](docs/images/orbit_poster.jpg)](https://github.com/oscarbarberasaez/orbital-worlds/releases/download/v2.0.0/orbit_1min_1080p60.mp4)

*A whole orbit at 420 km and 50° of inclination in one minute (1080p, 60 fps,
[orbit_1min_1080p60.mp4](https://github.com/oscarbarberasaez/orbital-worlds/releases/download/v2.0.0/orbit_1min_1080p60.mp4), 38 MB, in the release v2.0.0): the clouds of
2026-09-22 at the imagery's full ~490 m wherever the camera looks, the dusk, the night side
lit by the Moon with its cities, the sunrise. Rendered with `examples/render_orbit.py`.*

| | |
|---|---|
| ![Cumulus over the Pacific](docs/images/orbit_pacific.jpg) | ![The American West](docs/images/orbit_west.jpg) |
| ![Sun glint on the Southern Ocean](docs/images/orbit_glint.jpg) | ![Dusk over eastern Canada](docs/images/orbit_dusk.jpg) |
| ![Night over North Africa, moonlit, its cities](docs/images/orbit_night.jpg) | ![Sunrise](docs/images/orbit_sunrise.jpg) |
| ![Hawaii](docs/images/hawaii.jpg) | ![Limb](docs/images/limb.jpg) |
| ![The disc from 20 000 km](docs/images/disc.jpg) | [![A model of the Jason-3 satellite rendered in Blender over the Earth](docs/images/blender.jpg)](docs/media/engines_sunrise.mp4) |
| [![The same model rendered in Isaac Sim](docs/images/isaac.jpg)](docs/media/engines_sunrise.mp4) | [![The same model rendered in MuJoCo](docs/images/mujoco.jpg)](docs/media/engines_sunrise.mp4) |

*Last three: a model of the Jason-3 satellite (NASA/JPL-Caltech's 3D model of the Jason
series) at the same step in Blender (Cycles), Isaac Sim (RTX) and MuJoCo, each lit by the Sun
and the Earth's light of that step, with the Earth composed in the loop by
`examples/blender_render_target.py`, `isaac_render_target.py` and `mujoco_render_target.py`.
Click for a video: a sunrise in orbit in the three engines at their fast settings (rendered at
1080p, a step every 0.77 s of the orbit, shown side by side at a third of that size), exposed
in the loop ([docs/media/engines_sunrise.mp4](docs/media/engines_sunrise.mp4); see
[docs/assets.md](docs/assets.md)).*

## How it works in one paragraph

Each pixel's ray is traced against the WGS84 ellipsoid on the GPU (PyTorch, or one NVIDIA Warp
kernel per frame).

- The clear surface and the clouds come from equirectangular products built from NASA GIBS
  imagery of one day:
  - a **global** product at ~2.6 km;
  - a **tiled** product: the whole globe at the imagery's ~490 m in blocks, loaded around each
    view as the camera moves (a whole orbit);
  - or a **patch** at up to ~490 m over the ground a fixed set of cameras sees.
- The clouds' optical depth comes from their own reflectance, inverted with a radiative-transfer
  table (DISORT, Mie water droplets) at the Sun the satellite saw them with; the same table gives
  each cloud its angular reflectance (forward peak, glory, cloudbow, thin clouds at a low Sun).
- The ray marches through the cloud column, then through the air: single scattering along the
  view ray, all higher orders from a precomputed table, the Sun's transmittance along the
  refracted ray.

[docs/model.md](docs/model.md) describes the physics and its declared approximations.
[docs/data.md](docs/data.md) describes the data, their sources and licences.

## Installation

Python 3.10+ with PyTorch, CUDA strongly recommended. The renderer plans its GPU memory within
a budget (see GPU memory and speed): ~7 GB at full quality for the global product and a
full-resolution patch, down to ~2.5 GB (~0.8 GB without the patch).

    # a ready-made product on an NVIDIA GPU: the renderer and its warp kernel
    uv venv && uv pip install -e ".[fast]"
    # Windows native CUDA server (recommended on Windows: avoids WSL2 TCP and /mnt/c overhead;
    # uses cu128 for RTX 50-series / CUDA 12.8+ GPUs, or match your CUDA version on pytorch.org)
    uv venv server-venv --python 3.12
    uv pip install --python server-venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python server-venv/Scripts/python.exe -e ".[fast]"
    # without an NVIDIA GPU: the package alone (PyTorch; on the CPU much slower, the exact Earth)
    uv venv && uv pip install -e .
    # to build the products yourself (Data, below): add the data extra
    uv pip install -e ".[data,fast]"        # or ".[data]" without an NVIDIA GPU
    # or with pip, e.g. in Isaac Sim's Python (torch, numpy and OpenCV are already there)
    python -m pip install -e . --no-deps

The package alone renders a ready-made product and serves the engines (`orbital-worlds serve`):
on the CPU, without Warp, SciPy, sgp4, ecCodes or h5py, `render` and `serve` start on the
global product alone, with no tiled product. The `data` extra (scipy, sgp4, eccodes, h5py) is
needed only to build the products. The `fast` extra (NVIDIA Warp, `warp-lang`; or
`python -m pip install warp-lang`) adds the warp backend, a single GPU kernel per frame on an
NVIDIA GPU (see Backends and quality tiers); install it in the Python that runs
`orbital-worlds serve` for the engines. On Windows, running the server natively in a Windows
CUDA venv (instead of WSL2) automatically uses same-host SharedMemory and local NTFS writes,
giving the highest frame rates across MuJoCo, Blender and Isaac Sim (see
[Fastest setup](docs/assets.md#fastest-setup-native-server-sharedmemory-and-pipelining)). PyTorch's
wheels on PyPI for Windows have no CUDA: install PyTorch's CUDA build first (as above). With Triton
installed (Linux) the PyTorch backend's long elementwise chains are compiled into fused kernels;
otherwise they run eagerly (`ORBITAL_WORLDS_COMPILE=0|1` forces it).

## Quick start with a ready-made product

To see a first image without downloading or building the data (no extra needed), take the
global product of 2026-09-22 (~2.6 km, built by this version with
`globe --at 2026-09-22T22:20:00Z`: the water fractions, the NBAR land and the day's aerosol)
from the [release v2.0.0](https://github.com/oscarbarberasaez/orbital-worlds/releases/tag/v2.0.0)
(302 MB; its SHA-256 is in docs/data.md):

    curl -LO https://github.com/oscarbarberasaez/orbital-worlds/releases/download/v2.0.0/globe-2026-09-22.zip
    unzip globe-2026-09-22.zip
    echo '{"over": [30, -165, 3000e3], "look_at": [15, -140], "width": 1920, "height": 1080, "hfov_deg": 50}' > camera.json
    orbital-worlds render --globe globe-2026-09-22 --camera camera.json --utc 2026-09-22T22:30:00Z --output pacific.png

That is the Pacific from 3000 km. At ~2.6 km the global product suits views from that high;
from a low orbit it blurs, and the tiled product or a patch (below) give the ground its ~490 m.
The archive carries the attribution of its sources (`ATTRIBUTION.txt`). The archive of the
release v1.0.0 still renders, but with the fallbacks of a product without them: water told by
its colour, Lambertian land with GIBS's colour, the aerosol profile everywhere. The sections
below build the same product, and the full-resolution ones, for any date.

## Data

Nothing is downloaded at import time. Pick a date, download its inputs and build the global
product once:

    orbital-worlds download --data D:/earth --date 2026-09-22      # asks before downloading
    orbital-worlds clear    --data D:/earth --date 2026-09-22      # clear-sky composite of the month
    orbital-worlds terrain  --data D:/earth                        # decode ETOPO 2022
    orbital-worlds globe    --data D:/earth --date 2026-09-22 --output D:/earth/globe-2026-09-22

Then either the tiled product (the whole globe at full resolution: 17.6 GB, ~37 min with 6 processes)
for cameras that move anywhere:

    orbital-worlds tiles --data D:/earth --date 2026-09-22 --globe D:/earth/globe-2026-09-22 --workers 6 --output D:/earth/tiles-2026-09-22

or, per scene, a patch of the ground a fixed set of cameras sees:

    orbital-worlds scene-patch --data D:/earth --date 2026-09-22 --views views.json --output D:/earth/patch-scene

For a product meant for an instant (clouds moved by the wind to it, the day's jump on the night
side), add `--at 2026-09-22T22:20:00Z` to `download`, `globe` and `tiles`.

Sizes, times and licences: [docs/data.md](docs/data.md). The inputs are NASA open data (GIBS:
VIIRS, its cloud retrievals, the Blue Marble, the Black Marble and the MODIS/SRTM water mask;
GMAO's GEOS-FP aerosol; LP DAAC's MODIS MCD43A4 NBAR, through Microsoft Planetary Computer),
NOAA open data (ETOPO 2022, the GFS analyses), EUMETSAT OSI SAF's sea-ice concentration
(CC BY 4.0, which requires the attribution "EUMETSAT OSI SAF"), OPAC 4.0's aerosol optics
(public domain; Hess et al. 1998) and CelesTrak orbital elements. Acknowledge them in what you
publish.

## Usage

```python
from orbital_worlds import Camera, EarthRenderer

renderer = EarthRenderer("D:/earth/globe-2026-09-22", patch="D:/earth/patch-scene")

# a camera 420 km above 23 N 160 W looking at 19.5 N 155.5 W, 1920 x 1080, 40 deg wide
camera = Camera.over(23.0, -160.0, 420e3, 19.5, -155.5, 1920, 1080, 40.0)
radiance = renderer.render(camera, "2026-09-22T22:30:00Z")   # (H, W, 3) linear float32
image = renderer.to_srgb(radiance, camera, "2026-09-22T22:30:00Z")  # (H, W, 3) uint8
```

The Earth is the WGS84 ellipsoid: `Camera.over`, `geodetic_to_ecef` and the CLI take geodetic
latitudes and altitudes above the ellipsoid, as GPS receivers and orbit tools give them.
`EarthRenderer(..., shape="sphere")` renders a sphere of the equatorial radius instead.

Cameras use the computer-vision convention: optical axes x right, y down, z forward, an
intrinsic matrix `K`, and the position and rotation in ECEF or ECI (J2000). The helpers are:

- `Camera.looking_at` and `Camera.over`;
- `Camera.from_usd` for an Isaac/USD camera pose with a stage-to-ECEF transform.

The Sun comes from the UTC instant; `sun=` overrides it.

With the tiled product instead of a patch, each view loads the full-resolution ground it needs:

```python
renderer = EarthRenderer("D:/earth/globe-2026-09-22", tiles="D:/earth/tiles-2026-09-22")
views = [...]                                   # (camera, when) along a trajectory
for i, (camera, when) in enumerate(views):
    if i + 8 < len(views):
        renderer.prefetch(*views[i + 8])        # the patch 8 frames ahead, assembled in a thread
    radiance = renderer.render(camera, when, scale=0.5)   # rays at half resolution: ~3 x faster
```

`scale` renders the view with scale² of the rays and resamples it up: the sources are no
finer than ~490 m, so a 1080p camera that sees ~160 m a pixel keeps nearly all of their detail
at 0.5 (0.2–0.5 % of luminance off over 4 × 4 blocks). A new patch costs ~2 s, hidden by
`prefetch`; patches replace each other without anything changing on screen.

For what a sensor would read (motion blur, noise, saturation, automatic exposure; many
environments at once on the GPU), instead of a picture to look at: [docs/sensor.md](docs/sensor.md).

### Videos

`examples/render_orbit.py` renders a camera on a circular orbit, looking ahead past the horizon,
as a resumable sequence of frames and a video. Its exposure is planned over the whole sequence
(no lag at a dusk or a dawn, a twilight darker than the day, the night held for the city
lights: [docs/model.md](docs/model.md#camera-look)).

    # a whole orbit in a minute, 1080p, played at 60 fps (the video above, made with
    # `--renderer fast --quality exact`, the same image: ~2 min on an RTX 5080)
    python examples/render_orbit.py --globe D:/earth/globe-2026-09-22 --tiles D:/earth/tiles-2026-09-22 --output runs/orbit --frames 3600 --fps 60
    # the same with the warp kernel's realtime tier (the `fast` extra; see GPU memory and speed)
    python examples/render_orbit.py ... --renderer fast --quality realtime
    # 30 s at the real speed (7.66 km/s), 4K
    python examples/render_orbit.py ... --width 3840 --height 2160 --frames 1800 --fps 60 --step-s 0.0166667 --offset-s 680 --scale 0.5

Its options: `--renderer exact` (default: the PyTorch renderer) or `fast` (the warp kernel,
`orbital_worlds.fast`; with `--quality exact` or `realtime`); `--images jpg|png|none` (the
frames saved one by one, so that an interrupted run resumes; `none`: only the video);
`--video stream|end|none` (`stream`: encoded by ffmpeg in segments while the next frames
render; `end`: from the saved images once they are all there); `--encoder libx264` (default,
with `--crf` and `--x264-preset`, formerly `--preset`, still accepted) or NVIDIA's `h264_nvenc` /
`hevc_nvenc`, much lighter on the CPU. On the tiled product the fast
renderer assembles the next full-resolution patch in a thread while it draws the current one,
so a patch change does not stop the video.

`examples/orbit_target_video.py` films the same real-speed shot with a satellite in front of the
camera: the target flies that orbit nadir-pointing, the camera flies around it (70 deg) while
closing in from 12 to 5 m, Blender renders it with the Earth composed in the loop, and ffmpeg
makes the video (resumable; only the composed frames kept, ~1 MB each; the shot, the framing
and the provenance in its docstring; Blender runs with `--preset production`:
[Choosing a preset](docs/assets.md#choosing-a-preset)):

    python examples/orbit_target_video.py --output runs/orbit-target --asset my_sat.blend --asset-rotation -90 0 -90 --globe ~/earth/globe --tiles ~/earth/tiles --server-python ~/venv/bin/python --video videos/orbit-target.mp4

### Backends and quality tiers

`EarthRenderer(..., backend=...)` chooses what computes `render` and `environment`:

- `"torch"` (the default): PyTorch, on the CPU or a GPU. The validated reference.
- `"warp"`: one NVIDIA Warp kernel per frame on a CUDA GPU (`orbital_worlds.fast`, the `fast`
  extra). Each pixel is one GPU thread that follows its ray through every stage in registers
  (the ground hit, the texture reads, the cloud and air marches, the composition, the night
  terms) with the same equations, instead of passes over arrays of millions of rays.
- `"auto"`: `"warp"` where it can run (Warp installed, a CUDA device, the renderer's settings
  supported), else `"torch"`. `renderer.backend` says which was taken.

```python
renderer = EarthRenderer(globe, tiles=tiles, backend="warp", quality="realtime")
```

The warp backend has two tiers, `quality=`:

- `"exact"` (the default): PyTorch's estimator. Only the random offsets of the cloud march's
  samples differ (a hash of each sub-pixel instead of PyTorch's draws): the noise pattern
  changes, not its statistics. With `jitter="exact"` it takes PyTorch's draws and gives the same
  image up to rounding (relative p99 < 1e-3).
- `"realtime"`: for video (42–49 fps at 1080p on an RTX 5080, see GPU memory and speed). The cloud
  march takes its steps only between the lowest base and the highest top of the clouds near each
  ray, in stretches of ~300 m of ground (from 8 steps instead of 64 down to the ground): nearer
  the converged march than the exact tier's, in a third to two thirds of the time
  ([Computation](docs/model.md#computation)). The air's single scattering along each ray (its transmittance and
  in-scattering, whether the ray ends on the ground, in space, on the clouds' shell or on the cirrus
  veil) is read bilinearly from a table of the exact march made for each frame, over the range of
  impact parameters and azimuths about the nadir the frame sees (256 x 64 per end), and the night's
  airglow from a table of 1024 impact parameters (it depends on nothing else). Both apply to a
  camera above the air. Compared with the PyTorch renderer on 26 stills and clips (22 stills and 4
  clips: day, night, terminator, limb, a moving camera), it passes the strictest tier of that
  comparison, set from what separates two runs of the PyTorch renderer with different random draws:
  mean ΔE00 ≤ 0.3, PSNR ≥ 42 dB, 95 % of the pixels within 2 levels of 8 bits, and limits on flicker
  and on one-frame jumps (each relaxed where those two runs differ more).
  `orbital_worlds.fast.RealtimeOptions` holds its settings.

From the command line, `orbital-worlds render` and `orbital-worlds serve` take `--backend
auto|torch|warp` (default `auto`) and `--quality exact|realtime` (default `exact`);
`orbital-worlds environment` and `environments` take `--backend`. From Python,
`EarthServer.start(..., quality="realtime")` (and `EarthServer.wsl_command`) start the server
with that quality; without it, the server's default. The engines' examples start
`orbital-worlds serve` with these defaults: on the warp backend where it can run, else on
PyTorch, where the realtime Earth they ask for becomes the exact one (how to tell which ran:
[Choosing a preset](docs/assets.md#choosing-a-preset)).

### GPU memory and speed

`EarthRenderer(..., vram_gb=4)` keeps the renderer within 4 GB of GPU memory (`--vram 4` in the
CLI); without it the budget is what is free on the device. Within the budget it takes, in
this order, 16-bit textures; 8-bit sRGB textures (luminance within 0.5 %); the global layer at
1/2 or 1/4 of its resolution (it blurs; a patch keeps its own); then as many rays per call as
the rest allows, which is faster. `renderer.memory_plan` shows the choice;
`texture_bits=8|16` and `globe_reduce=1|2|4` fix it. The plans it takes with the PyTorch
backend, the 15360 x 7680 global product and the tiled product, 1920 x 1080 views by day and at
night (measured with `examples/benchmark.py --tiles <tiles> --views nadir,night --vram <budget>`
on an RTX 5080, Linux, 2026-12-21; the peak of PyTorch's allocator over the load and the views,
and the steady time of a view):

| budget | plan (texture bits, global layer, rays per call) | peak GPU memory | day / night |
|---|---|---|---|
| free (13.4 GB) | 16, full, 4 M | 6.8 GB | 0.27 / 0.59 s |
| 6 GB | 8, 1/2, 1.65 M | 3.5 GB | 0.34 / 0.73 s |
| 4 GB | 8, 1/2, 0.8 M | 2.4 GB | 0.40 / 0.76 s |
| 3 GB | 8, 1/2, 0.7 M | 2.3 GB | 0.39 / 0.81 s |
| 2.5 GB | 8, 1/4, 0.45 M | 2.0 GB | 0.51 / 1.06 s |

Speed, measured with `examples/benchmark.py` on an NVIDIA GeForce RTX 5080 (16 GB, WSL2 on
Windows 11, PyTorch 2.9 with Triton 3.5, Warp 1.19; 2026-12-21, 2.0.0), the
15360 x 7680 global product and the tiled product, the free budget; the steady time of a view,
its full-resolution patch already assembled (`--tiles <tiles> --backend torch|warp --quality
exact|realtime`), the median of 10 renders after the first:

| backend | nadir | oblique | limb | night | earthshine map 2048 x 1024 |
|---|---|---|---|---|---|
| PyTorch | 279 ms | 292 ms | 231 ms | 601 ms | 511 ms |
| warp, exact | 18 ms | 19 ms | 14 ms | 29 ms | 18 ms |
| warp, realtime | 16 ms | 17 ms | 12 ms | 22 ms | 13 ms |

On Windows (Python 3.12, PyTorch 2.11, Warp 1.20, the products read from WSL) the warp times are
the same within 1 ms; PyTorch, without Triton, takes 2.5 s by day and 5.2 s at night.

The views are 1920 x 1080 from 420 km over Hawaii: a 50 mm lens straight down (nadir) and
towards the islands (oblique), a 24 mm lens along the horizon (limb), the oblique view at
local midnight (night: city lights, airglow, the Moon). At 512 x 512 a view takes 65–149 ms
with PyTorch, 5.1–6.1 ms with warp exact and 4.4–5.3 ms with warp realtime (nadir, oblique,
night).

Loading the global and tiled products takes 6–7 s on Linux (11 s on Windows, reading them from
WSL). The first view of a process also assembles its patch and, with PyTorch and Triton,
compiles the fused kernels: 30 s with PyTorch, 2.1–2.4 s with warp, whose kernel is compiled
once per machine and version and then cached on disk (155 s the first time, measured before
2.0.0). The peak of PyTorch's allocator over these views was 6.4 GB with PyTorch and 5.0 GB
with warp. Without Triton
(`ORBITAL_WORLDS_COMPILE=0`, or Windows without Triton) the PyTorch backend runs eagerly: slower,
with no compilation.

A video, `examples/render_orbit.py` at 1920 x 1080 on the tiled product: 300 frames a 3.1 s
step apart, from the day over North America through the dusk to the night over the Atlantic,
9 to 24 patches assembled on the way, end to end (render, exposure, copy back, the JPEGs saved
and the video encoded with libx264 as it goes; the frames per second sustained over the clip
after its first frame, the Earth alone, not the speed it plays at; Linux, 2026-12-21):

| renderer | frames per second | median frame | p95 | worst frame after the first |
|---|---|---|---|---|
| PyTorch (`--renderer exact`) | 3.5 | 272 ms | 366 ms | 0.66 s |
| warp, exact (`--renderer fast`) | 40 | 19 ms | 42 ms | 0.16 s |
| warp, realtime (`--renderer fast --quality realtime`) | 42 | 18 ms | 37 ms | 0.23 s |

The first frame compiles the kernels and assembles the first patch: 26 s with PyTorch,
2.0 s with warp. The worst frames after it wait for a patch whose assembly in its thread
has not finished when the view leaves the current one. With the fast renderer the JPEGs and
the encoding cost a few frames a second: without the JPEGs and with the video encoded on the GPU
(`--images none --video stream --encoder h264_nvenc`, 300 frames a 3.0 s step apart, frames 20
onwards) the clip runs at 44 frames a second (exact) and 49 (realtime), on Linux and on Windows
with the tiled product read from WSL alike (2026-12-21).

The look uses a daylight white balance by default, so sunlit clouds stay white.
`CameraModel(white_balance="auto")` (`--white-balance auto` in the CLI) balances each image
as a camera on automatic white balance would. Hazy, oblique views then look closer to
astronauts' photographs.

### Your objects: Blender, MuJoCo, Isaac Sim

orbital-worlds draws the Earth; your engine draws the satellite (or the robot, or the debris)
with a transparent background, composed over the Earth rendered for the same camera, instant
and light. The simulation runs outside, with its own dynamics, manoeuvres and control: every
frame it sends a *step* (the instant, the target's position, velocity and attitude, the
servicer's camera; `orbital_worlds/steps.py`), and the engine renders that state. One example per
engine does it, in the target's LVLH frame of the step:

- `examples/blender_render_target.py` (Cycles): your asset in any format Blender imports
  (`--asset model.glb`), the Earth's light as the world shader; several vehicles in one scene
  (a formation, a crossing), each hiding and shadowing the others:
  [docs/blender-multisatellite.md](docs/blender-multisatellite.md);
- `examples/mujoco_render_target.py`: your MJCF or mesh (`--asset model.xml`), depth as ground
  truth; several vehicles from the built-in satellite, `.obj`/`.stl` meshes or MJCF files, with
  a label for each (`--ids`): [docs/multisatellite.md](docs/multisatellite.md);
- `examples/isaac_render_target.py` (RTX): a USD target (`--target-usd`); several vehicles from
  the built-in satellite, USD files or URIs, checked with pxr on the CPU but not yet rendered
  with RTX: [docs/isaac-multisatellite.md](docs/isaac-multisatellite.md).

Several cameras in each step (an exterior view and the ones on a servicer's wrists):
`examples/several_cameras.py` is the loop that draws them together, each sharing the Earth the
others see, and [docs/several-cameras.md](docs/several-cameras.md) its rules.

With `--steps -` an engine reads the steps on its standard input as the simulation writes them
and answers each with the paths of what it rendered, so the simulation can run it in its loop
(`orbital_worlds.client.EngineSession`; `examples/closed_loop.py` corrects a camera's pointing
from each image it gets back). Every step lights the scene from its own state: the Sun along the
ephemeris, eclipsed by the Earth through the air, and the Earth's light made for that place and
instant by `orbital-worlds serve`, a server the engine starts (natively when `--server-python` is a
local executable, using SharedMemory on the same host, or through WSL on Windows when given a POSIX
path) and which works while the engine renders; with `--compose` it also renders the Earth behind
every frame and exposes the sequence as a camera would: metered continuously through the day, the
dusk, the night and the dawn, the white following it with a lag (`--compose-scale 0.5` traces a
quarter of the Earth's rays: faster, with a limb in steps in a video). In batch runs (anything
other than `--steps -`), 1-frame pipelining (`--pipeline`, on by default; `--no-pipeline` disables
it) overlaps frame *N*'s composition on the server with frame *N+1*'s render in the engine — and
in Isaac Sim (`--capture direct`) also pipelines Kit's internal annotator latency so each step
runs only `--subframes` updates instead of `--subframes + latency` — giving bit-identical (or
within 0.16/255 DLSS MAE in Isaac) images at significantly higher throughput; closed-loop
`--steps -` stays synchronous. Without `--steps`, a scripted orbit with a tumbling target and an
approaching camera stands in for a simulation:

```
python examples/mujoco_render_target.py --output runs/mujoco --globe ~/earth/globe-2026-09-22 \
    --server-python ~/venv/bin/python --compose
python examples/closed_loop.py --output runs/loop -- python examples/mujoco_render_target.py \
    --output runs/loop --steps - --globe ~/earth/globe-2026-09-22 --server-python ~/venv/bin/python
python examples/compose.py --run runs/mujoco --globe D:/earth/globe-2026-09-22 --tiles D:/earth/tiles-2026-09-22 --video 25
```

**Where to start: `--preset iterate`**, the default of the three examples (developing,
iterating, closed loops), at `--width 1920 --height 1080` (the examples default to 1280 x 720),
with `--compose --compose-scale 1 --drop-raw`, `--tiles <tiles>` (optional: without it the
ground is the global layer's ~2.6 km) and the server on the warp backend (the `fast` extra in
its Python). For results and videos to keep, `--preset production` (the three examples): `iterate`'s
render with the Earth stable from frame to frame (its rays reused from frame to frame by the
server, `--server-reuse world --server-reanchor whole`, 2 × 2 rays a pixel where they are not and,
with `--tiles`, the whole Earth in view at the tiles' resolution, within `--server-vram 13`); it
needs `--compose`.
The reuse and where it gains less: [docs/assets.md, Reuse](docs/assets.md#reuse). The exact
Earth is an option of its own (`--earth-quality exact`, the three engines), and Cycles at 128
samples in Blender too (`--engine cycles --samples 128 --no-render-box`).

`examples/orbit_target_video.py` runs the Blender example with `--preset production`. What
each asks for, the measurements and their conditions, the commands at 1080p, what `--drop-raw`
discards, how to tell whether the server fell back to PyTorch, and ffmpeg's libx264 for the
videos:
[docs/assets.md, Choosing a preset](docs/assets.md#choosing-a-preset).

[docs/assets.md](docs/assets.md) explains the steps and the closed loop, the stage, the
cameras (one or [several of a scene](docs/several-cameras.md) in each step), the light's
units and the earthshine per engine, how to bring in assets, the run contract for your own
engine, composing in the loop or afterwards, and the pitfalls.

With a 5772 K light (`colorTemperature`), Isaac's channels match the default camera model to
0.4 %.

### Earthshine

In low orbit the Earth lights the target's faces turned towards it with up to ~30 % of the
Sun's irradiance. `EarthRenderer.environment` (`orbital-worlds environment` in the CLI) renders
the light arriving at a point from every direction: the Earth, its clouds and its air, without
the solar disc. It writes an equirectangular HDR map in the units of the camera model, with a
JSON beside it giving those units. Use it as the scene's dome light:

    orbital-worlds environment --globe D:/earth/globe-2026-09-22 --lat 21 --lon -157.5 --altitude-km 420 --utc 2026-09-22T22:20:00Z --output env.hdr

The engine examples have these maps made in the loop for every step's state (`orbital-worlds
serve`). The Isaac example does three things with them:

- it brings the map to its light's `k_rgb` through the dome's colour and intensity;
- it turns the dome by 180° about Z (Isaac's latlong layout) and hides it from the camera;
- it calibrates the dome's intensity on a grey panel under a uniform dome. RTX's
  `UsdPreviewSurface` diffuse is not Lambertian: it is weighted by 1 − F(θ) (Schlick, F0 = 0.04)
  even with no specular colour, which the calibration and the check take into account.

On panels facing the Earth and each horizontal direction away from the Sun, the measured
radiance matches the map's prediction within ±2.5 %. A calibration that looks at a uniform dome
directly, with no material, gives the same intensity within 0.08 %; the residual is RTX's own:
a panel under a coloured dome loses up to 4 % in one channel while the dome seen directly keeps
its colour exactly, so dome lighting in RTX holds to ~±3 % per channel. RTX also weights the
diffuse by the viewing angle: a face is w(max(θ incidence, θ view)) times a Lambertian one, so
a face seen at 75° comes out ~23 % darker even when lit square on.

The Blender example uses the map as its world shader, unturned (orbital-worlds's latlong layout
is Blender's): its `--check-earthshine` matches the map within 0.4 %. MuJoCo has no
environment light; its example fits seven directional lights and an ambient term to each map,
their directions chosen for that light (worst panel 8 % in daylight and at night, 1.2 % at
sunset). See [docs/assets.md](docs/assets.md).

### Eclipses

`orbital_worlds.sunlight(position, utc)` gives the sunlight reaching a point in space relative to
the full Sun, per channel: 1 in full sun, 0 in the Earth's umbra, and in the penumbra the solar
disc cut by the Earth and seen through the air (dimmed, refracted, first bluish through the
ozone then red). Multiplied into an engine's Sun light, a target in the Earth's shadow goes
dark. From 420 km the Sun sets through the air over ~2.4° of the orbit (~35 s).
`orbital_worlds.eclipse.sunlight_approx` is the same without PyTorch (a table of it, 0.0044 at
worst over 800 penumbra cases: `validation/eclipse.py`), for the engine examples.

## Validation

- **Unit tests.** `pytest`; GPU tests run when CUDA is present.
- **The numbers in these docs.** `validation/` holds one script per number the docs check
  against a tolerance (the geometry, the eclipse table, the clear sky against a Monte Carlo,
  the clouds against DISORT and against MYSTIC (Mayer 2009) in the IPRT case A5 (Emde et al.
  2015), the fast renderer against PyTorch, the exposure against ISS photographs, ...). Each
  checks it against a stated tolerance and records the result with the environment that
  produced it; `validation/README.md` lists them with their last results. Figures measured
  once with a script of our own, not in `validation/`, are marked so where the docs give them.

## Limits

- **Clouds in time.** A global product built for an instant (`globe --at`) moves each cloud
  with the NOAA GFS wind at its height from its pass's time to that instant. Clouds do not
  grow, decay or form, and renders far from that instant see them as they were then.
- **Clouds in shape.**
  - Tops and thicknesses come from the day's VIIRS retrieval, smoothed over 5 km (~10 km on the
    global layer) and capped at 12 km by the GIBS colour scale; the cirrus are a veil at 10 km.
  - Independent columns: lit sides and shadows between clouds only through an approximate
    relief term.
  - Detail below ~490 m (patch) or ~2.6 km (global) is synthetic or absent; cumulus smaller
    than the texel can be drawn with an option (`subtexel_cumulus`, off by default,
    provisional).
- **Ice.** Over permanent ice and snow (land that the Blue Marble and the month's clear
  composite both see white) clouds are not separated from the ice: true colour cannot tell
  them apart, and the ice is drawn as surface. Over sea ice (its concentration from the OSI SAF
  microwave analysis, through the clouds) only what is brighter than the ice is cloud, so ice
  brighter than the day's typical one reads as thin cloud, and clouds over the ice lose
  contrast. A fresh snowfall is told from cloud only above 4000 m and where the day's
  retrieval sees no cloud within 10 km; elsewhere it reads as cloud.
- **Water.** The sea glints with one Cox–Munk roughness for the local wind: no calm slicks
  or rough patches (a lake seen near the mirror direction renders uniformly white). A shallow
  sea floor is the day's coloured excess at the top of the atmosphere, somewhat darker than it
  is.
- **Night side.** City lights come from the NASA Black Marble 2016 composite at ~2 km, so they
  are of 2016 and blur into blocks below that scale; they do not light the air around them.
  The composite saturates at ~12 nW cm⁻² sr⁻¹ (calibrated against the VIIRS radiance): city
  centres brighter than that are flat plateaus. The moonlit Earth and the airglow (a green
  layer at 95 km, a red one at 250 km) are physically scaled but approximate; the airglow is a
  faint line in an exposure for the cities (at the limb ~1 % of a sequence's night white:
  nearly black in the videos; ~2.5 % of a still's).
- **Coverage.**
  - The polar night has no clouds.
  - The gaps between one satellite's swaths are filled from the other two VIIRS of the day;
    where none of them saw the ground, there are no clouds.
  - A daily mosaic jumps by a day somewhere: at the antimeridian, or on the night side of the
    instant a global product is built for (`globe --at`). There the two days are blended
    over ~4.5° (their clouds a day apart overlap, softly, instead of a straight cut). The jump
    is fixed to the ground, at the longitude where it is 1:30 local at that instant, and the
    Sun goes on: it stays in the dark from ~7.5 h before the instant to ~4.5 h after it (at
    the equator; less towards a summer pole), and outside that span it shows by day. So one
    product serves a simulation of up to ~12 h, built for the instant 1.5 h after its middle;
    a longer one sees the jump by day somewhere.
  - The seams between a satellite's passes are filled from the other two; where all three
    have a seam or a gap, or where only a satellite with glint saw the ground, a faint seam can
    remain.
- **Exposure.** The automatic exposure is an aesthetic choice fitted on a handful of
  astronaut photographs. A camera in manual mode (`to_srgb(..., settings=...)`: exposure time,
  f-number, ISO) is set by the camera, not the image. Against 35 ISS photographs of the data's
  day (five scenes, mostly desert, with the Mediterranean and the Levant coast) the exposure's
  scaling with the settings holds to ~0.2–0.5 stops out of sample; the absolute level is 0.9
  stop off the standard output sensitivity (CIPA DC-004, after ISO 12232) for NASA's catalogue
  JPEGs (camera and radiance not separable from JPEGs); the open sea, relative to the land
  beside it, renders ~0.4 stops brighter than in the photographs (−0.1 to +0.7, uncertain with
  the JPEGs' tone curve; `validation/results/iss_exposure.json` stores it as the photograph's
  residual, with the opposite sign). Provisional.
- **Memory and time.** See GPU memory and speed: below ~2.5 GB of GPU memory with the global
  product and a 51 Mpx patch (~0.8 GB with the global product alone) the renderer refuses to
  plan; a smaller patch, or the CPU, then. With the tiled product the plan counts a patch of
  6144² texels, a prefetched one with its sources and the CUDA graphs (on an RTX 5080: a peak
  of ~10 GB of the 14.6 GB free); with a smaller budget it takes smaller patches
  (`tiled_px`), and below 6 GB it leaves the graphs out.
  The first view of a process compiles the kernels (~30 s with Triton, ~2 s with warp).

## Citing

If you use orbital-worlds in your work, cite it with the data in [CITATION.cff](CITATION.cff)
(GitHub's "Cite this repository").

## License

Apache-2.0 ([LICENSE](LICENSE)). The data have their own terms ([NOTICE](NOTICE),
[docs/data.md](docs/data.md)).
