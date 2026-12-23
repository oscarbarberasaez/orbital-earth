# Your objects over the Earth: satellites, robots, simulations

orbital-earth renders only the Earth. Everything else — a satellite, a servicer's robot arm, a
debris fragment — is rendered by an engine you already use (Blender, MuJoCo, Isaac Sim or your
own), with a transparent background, and composed over the Earth rendered for the same camera,
instant and light. The simulation (the spacecraft's dynamics, their manoeuvres, your perception
and control) runs outside: it sends the state of every frame, and the engine renders it. This
page covers:

- the steps a simulation sends, and the closed loop;
- the stage: the engine's world placed on the Earth;
- lighting it in the units the Earth is rendered in, as the state changes;
- getting your assets in (and several vehicles in one scene: Blender
  [blender-multisatellite.md](blender-multisatellite.md), MuJoCo
  [multisatellite.md](multisatellite.md), Isaac Sim
  [isaac-multisatellite.md](isaac-multisatellite.md));
- composing the result.

```
your simulation              the engine (Blender, MuJoCo, Isaac)        orbital-earth serve
---------------              -----------------------------------        -------------------
a step every frame:   --->   stage = the target's LVLH frame now  <---  the Earth's light for
  utc, target's              Sun along the ephemeris, eclipsed           this state (a map)
  position, velocity,        the target, the camera where you put them
  attitude, the camera       -> RGBA (transparent) + depth         --->  the Earth behind it,
                      <---   the answer: the frame's paths         <---  the camera look
```

The repository has one example per engine. All three render the same steps and write the same
*run* folder, which `examples/compose.py` composes afterwards; with `--compose` the Earth is
composed in the loop instead.

| | Blender (Cycles) | MuJoCo | Isaac Sim (RTX) |
|---|---|---|---|
| example | `examples/blender_render_target.py` | `examples/mujoco_render_target.py` | `examples/isaac_render_target.py` |
| assets | glTF/GLB, OBJ, FBX, STL, USD, Alembic, .blend | MJCF (with its meshes), OBJ, STL | USD |
| earthshine | world shader, exact (±0.4 %) | 7 lights + ambient fitted to each map (worst panel 8 %) | dome light (±2.5 %, RTX's diffuse; 8–14 % at sunset) |
| output | linear float, EXR | 8 bits, linear (a gain per frame in the shadow) + depth | half float, `HdrColor` (a gain per frame in the shadow) |
| presets (which to use: [Choosing a preset](#choosing-a-preset)) | `iterate` (default), `production` | `iterate` (default), `production` | `iterate` (default), `production` |

## Choosing a preset

**Where to start.** `--preset iterate`, the default: one configuration for the three engines,
for developing, iterating and closed loops (fast; the server within the examples' default
`--server-vram` of 8 GB of GPU memory), the one to start from and the one measured below:

1. **Install** orbital-earth with the `fast` extra in the Python that runs the server
   (`--server-python`): `uv pip install -e ".[fast]"` (README, Installation). The `fast` extra
   is NVIDIA Warp, the server's warp backend. Without an NVIDIA GPU, install the package alone
   (`uv pip install -e .`): the server then renders on PyTorch (on the CPU without CUDA), much
   slower, and always the exact Earth. The `data` extra is needed only to build products
   yourself (`".[data,fast]"`). Blender's and MuJoCo's own Python need only NumPy (the examples
   import orbital-earth from the checkout), and MuJoCo's also `mujoco` (`python -m pip install
   mujoco`); Isaac Sim's: README, Installation.
2. **The products.** The global product (the release's, or `orbital-earth globe`) is enough to
   run. The tiled product (`orbital-earth tiles`, 17.6 GB) is optional and separate: the global
   product and the release do not include it. Without `--tiles` the ground is the global
   layer's ~2.6 km; with it, the imagery's ~490 m.
3. **Run** the engine with `--preset iterate` (the default), `--width 1920 --height 1080` (the
   examples default to 1280 x 720), `--compose --compose-scale 1` (the Earth in the loop, one
   ray a pixel: the default scale), `--tiles` and `--drop-raw` (the commands below).
4. **Check** that the server ran on Warp (What actually ran, below).

The presets and the settings beyond them (every option a preset sets can still be given on its
own, and wins; the settings that are not a preset are options alone):

| configuration | use it for | the engine renders | the Earth asked of the server |
|---|---|---|---|
| `--preset iterate`, the default (all three engines) | where to start: developing, iterating, closed loops | Blender: EEVEE drawn off screen, 4 samples, the target's box alone. Isaac Sim: 2 RTX subframes of 4 samples, `--drop-raw` with `--compose`. MuJoCo: the same render whatever the Earth | the realtime Earth (`--earth-quality realtime`), one ray a pixel, the server's default tiled patch (the largest of 4096, 3072, 2048 or 1024 texels within `--server-vram`, default 8 GB; 18° at 4096) |
| `iterate` with `--compose-supersample 2 --compose-supersample-where grazing` (all three engines) | iterating with the limb in view | as `iterate` | as `iterate`, with 2 × 2 rays where the Earth is seen grazing (near the limb), one ray elsewhere (§5) |
| `--preset production` (all three engines) | results and videos to keep, the Earth stable from frame to frame (needs `--compose`, and `--tiles` for the patch) | as `iterate` | the realtime Earth, its rays reused from frame to frame (`--server-reuse world --server-reanchor whole`: [Reuse](#reuse)) and 2 × 2 rays a pixel where they are not (`--compose-supersample 2`) and, with `--tiles`, the whole Earth in view at the tiles' resolution (`--server-tiled-px 7168`: a patch of 31.5° instead of 18°; `--server-vram 13`); the server's handover its default, `prefetch` (`--server-handover single` where the card's memory falls short) |
| options, not a preset: Blender `--engine cycles --samples 128 --no-render-box --earth-quality exact`; Isaac Sim `--subframes 16 --spp 1 --earth-quality exact`; MuJoCo `--earth-quality exact` | the exact Earth in the three engines and, in Blender and Isaac Sim, a higher-quality render of the satellite; Blender's is what its `iterate` is scored against (§4) | Blender: Cycles, 128 samples, OptiX's denoiser, the whole frame. Isaac Sim: 16 RTX subframes of 1 sample (with `--compose`, `--no-drop-raw` keeps the raw frames). MuJoCo: the same render | the exact Earth (`--earth-quality exact`), one ray a pixel |

**Measured.** Blender, `--preset iterate` at 1920 x 1080, a model of Jason-3 (its 247 meshes
joined), `--compose --drop-raw`, the tiled product, the server on the warp backend (its line
checked) within its default 8 GB, through a sunrise in orbit: 851 steps, one every 0.77 s of the
orbit, a map of the Earth's light every 10 s of the steps' time (`--environment-every 10`; the
default, 1 s, makes ten times more maps). The first step left out (the server's start, its first
patch and map: ~6 s), the composed images were written at **~29–31 frames a second,
sustained** over the run; with `--compose-supersample 2 --compose-supersample-where grazing`,
at ~15–16. Two runs of each case, one of the two instrumented to log the tiled patch's changes.
An RTX 5080, Blender 5.3 on Windows 11, the server in WSL2 with Warp 1.19. These rates are a
reference measured on 2026-12-03 (before 2.0.0), before the later changes to the client
(`orbital_earth/client.py`), not a measurement of every later version. MuJoCo was run on this
path with another target and with its steps waiting for the fit of its lights (§4, MuJoCo): its
rate is not comparable and is not given.

**`iterate` against `production`, paired** on another scene with the same version of 2026-12-03 (before
the later changes to the client, like the rate above): 240 consecutive steps at 1920 x 1080, the
model of Jason-3, a camera of 40°, `--compose --drop-raw` with the tiled product, the server on
the warp backend within each preset's budget (8 and 13 GB), an RTX 5080, two runs of each preset
alternated. `iterate` delivered **~33.5 composed frames a second** and `production` **~13.1**: a
step's median 27.2 ms against 73.1 (p95 ~34 against ~80); the server's Earth 20.0 ms against
65.2 and Blender's render ~9.8 ms in both, the server rendering the Earth while Blender renders
its frame (so a step is not the sum of the two); the whole card's peak GPU memory (sampled every
~1 s) 6.9 GB against 9.2 (~1.1 GB taken before the start). Only Blender's two presets were measured
under these conditions; Isaac Sim, MuJoCo and the options in the table above were not: the times in
§4 and §5 compare settings within their own sequences, and are not these rates.

**`production`'s image, measured on another scene** (24 steps of an approach at 1340 km,
1080p, a camera of 40°, against 8 × 8 rays a pixel), for its image, not its speed: the Earth's flicker (the
second difference in time of the difference to the reference, in 8-bit levels) falls from 6.37
with `iterate` and grazing to 1.70 on a 640 x 360 crop, and from 3.46 to 1.27 over the whole
frame; no change of resolution in view. `--server-vram 13` is the server's budget, not what it
takes: on the 15360 x 7680 global product the server's memory plan fits the 7168-texel patch in
it with 8-bit textures and the global layer (seen beyond the patch) at half its resolution, a
planned peak of 10.4 GB without the CUDA graphs' 1.2 GB. The same `--server-tiled-px 7168` with
`--server-vram 12` does not fit that product: the server stops (MemoryError).

**Handing a patch over.** `iterate` and `production` keep the server's default, `prefetch`: the next
patch assembled in a thread while the current one is drawn, two patches held meanwhile, the one
given up let go at the handover. `--server-handover single` is for when the card's memory falls
short (a heavier Isaac Sim scene, a smaller card): the tiled patch, its margin of blocks included,
is drawn as long as it holds the view; it is then given up, its memory back to the GPU, and the next
one assembled in the step that needs it: about 3 GB less at the peak, for a pause of 1.7-2.0 s at
each change of patch. **Measured** with Isaac Sim, 1120 steps of an approach in low orbit, at 1920 x
1080 with a camera of 40°, `--preset production --compose --compose-scale 1` with the tiled product
and without the reuse (`--server-reuse none`; with it: [Reuse](#reuse)),
the server on the warp backend, an RTX 5080 (16 GB), three runs with `prefetch` and three with
`single`, the memory sampled every 0.2-1 s (nvidia-smi and Windows' counters, the higher of the
two). With `prefetch`, the card reached 13.5-13.8 GB of its 15.9, the server 9.5-9.9 GB, and no step
took over 1 s, the first left out (the longest 0.47-0.83 s). With `single`, 10.3-10.7 GB while a
patch was assembled (the first, or the one change; ~7.6 GB otherwise), the server 6.7-6.8 GB, and
one step over 1 s, the first left out: the change of patch, 1.8-2.0 s (the next patch's assembly).
With either, none of Isaac Sim's memory moved to shared memory after the first step. The step's
median 92-94 ms against 93-100; the 1120 steps 117-121 s against 119-133. `single`'s images match
`prefetch`'s within the difference between two runs of Isaac Sim (up to ~1,700 of the 2.07 million
pixels differ by more than 8 levels), except the 5-12 frames between `prefetch`'s change of patch
and its own (10,000-12,700 such pixels, 0.12-0.31 level on average) and the 3 frames after its
change, whose mean is 0.06-0.17 level off (the three `prefetch` runs against two of the `single`
ones). Blender, a shot of 24 frames of `examples/orbit_target_video.py` that changes patch, one run
of each: the card's peak 9.9 GB with `single` against 12.6 GB, the server's 7.0 against 9.8 GB.
MuJoCo, the same 1120 steps, one run of each: the card's peak 11.4 GB with `prefetch` against 8.4 GB
with `single`, the server's 9.8 against 6.9 GB; with `prefetch` no step over 1 s after the first
(the longest 0.49 s), with `single` one, its change of patch, 1.7 s; the step's median 77 ms with
either. With `single` the server's Earth is the same from run to run; with `prefetch` the step that
takes the next patch depends on when its assembly ends. Beside Isaac Sim, with that scene and the
measuring machine's desktop (0.9-1.3 GB of other programs before each run), `production` without
the reuse left 2.1-2.4 GB of the card's 15.9 GB free at its peak; with the reuse, 0.75 GB (the
card's peak 15.2 GB with 1.9 GB of other programs before the run: [Reuse](#reuse)). With
a heavier Isaac Sim scene, `--server-handover single`.

### Fastest setup (native server, SharedMemory and pipelining)

For maximum throughput on Windows (or Linux), run `orbital-earth serve` natively in the same OS as
the engine rather than across WSL2:

1. **Native CUDA server environment (Windows).** Create a dedicated Python 3.12 venv with CUDA
   PyTorch and Warp (`warp-lang>=1.19`) — once per machine:

       uv venv C:\path\to\server-venv --python 3.12
       uv pip install --python C:\path\to\server-venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
       uv pip install --python C:\path\to\server-venv\Scripts\python.exe -e ".[fast]"

2. **Automatic native detection and SharedMemory.** When `--server-python` points to a Windows
   executable (e.g. `C:\...\python.exe`), `EarthServer.start` automatically runs the server
   natively (`wsl=False`) over `127.0.0.1` loopback and negotiates a 4-slot
   `multiprocessing.shared_memory` ring (`op="shm"`). Target RGBA crops transfer directly through
   shared RAM (~0.34 ms vs ~4.5–5.9 ms over WSL2 TCP) and composed PNGs / `.hdr` maps write
   directly to local NTFS instead of WSL's `/mnt/c` bridge. Passing a POSIX path (e.g.
   `/home/.../python`) still launches through WSL as before.
3. **1-frame batch pipelining (`--pipeline`) and Isaac Sim Kit latency pipelining.** Enabled
   automatically in batch runs (everything except `--steps -`) when `--compose` is set: step *N*'s
   `compose` overlaps with step *N+1*'s engine render (`EarthServer.compose_async`). Because the
   server processes requests in strict FIFO order (`earth(N)`, `compose(N)`, `earth(N+1)`,
   `compose(N+1)`), composed PNGs are bit-for-bit identical to `--no-pipeline`. In Isaac Sim with
   `--capture direct`, batch `--pipeline` also pipelines Kit's internal `latency`-update annotator
   queue so each step runs only `--subframes` `kit.update()` calls instead of `--subframes +
   latency` (halving RTX work at identical quality; verified against synchronous capture at
   0.16/255 mean MAE and zero frame lag). Closed-loop `--steps -` (`EngineSession`) keeps
   pipelining off automatically so every step is answered before the next arrives.
4. **Drop raw `.npy` when keeping only composed images.** Pass `--compose --drop-raw --tiles ...`
   (already default for Isaac Sim with `--compose`). Keep `--environment-raw` at its default (`True`)
   so environment maps travel as raw floats without synchronous `.hdr` round-trips.
5. **Fused Warp camera look, air-table caching, and EEVEE half-float offscreen.** On CUDA with
   `warp-lang`, `camera_look` and `meter` run fused Warp kernels (`orbital_earth.fast.look`)
   instead of eager PyTorch passes (eliminating ~600 MB/frame of intermediate VRAM traffic on
   Windows where Triton is unavailable), `FastRenderer` caches `air_table`/`glow_table` across
   close orbital frames for 1× `realtime` renders (`iterate`) while keeping `WorldReuse`
   (`production`) bit-exact, `Session.compose` composites in place without cloning the 25 MB
   Earth buffer, and Blender EEVEE uses an `RGBA16F` offscreen target with SIMD alpha cropping
   and 8-sample world-probe refreshes under `--drop-raw`.

**Measured (native Windows server + SharedMemory + pipelining + fused Warp look).** NVIDIA GeForce
RTX 5080 (16 GB), Windows 11, the server's PyTorch 2.11+cu128 and Warp 1.20.1, a model of Jason-3,
1920 × 1080, 40° FOV, `--compose --drop-raw --tiles` on the 15360 × 7680 global product and the
full tiled product read from WSL (`\\wsl.localhost\...`), 300 steps of `demo_steps` (10 s of an
approach by day over Hawaii at 30 steps a second), the first 3 left out; 2026-12-21 (2.0.0).
Each value is the median of 4 runs, the presets and engines alternated (the 4 runs of each case
within 6 % of each other); the frames a
second are sustained over the run (p95 of the step in brackets). *Steps in advance*: the batch run of the
examples, pipelined. *Closed loop*: `--steps -`, each step written to the engine only after the
previous one's reply, as a simulation would:

| engine | steps in advance, `iterate` | steps in advance, `production` | closed loop, `iterate` | closed loop, `production` |
|---|---|---|---|---|
| **MuJoCo** | **73 fps** (22 ms) | **38 fps** (28 ms) | **71 fps** (23 ms) | **37 fps** (29 ms) |
| **Blender (EEVEE)** | **59 fps** (31 ms) | **33 fps** (33 ms) | **57 fps** (23 ms) | **33 fps** (34 ms) |
| **Isaac Sim (RTX)** | **41 fps** (32 ms) | **27 fps** (42 ms) | **31 fps** (35 ms) | **19 fps** (92 ms) |

On 2026-12-18, before 2.0.0, the closed loop's runs had spread (the first of MuJoCo's and
Blender's `iterate` runs ~1.3–1.6 times faster than the three after it, the medians 54 and 45
fps); on 2026-12-21 they did not, and the closed loop came out near the steps in advance. The
cause of the earlier spread was not found. `production` costs more than
`iterate` by design: its reuse gives the Earth ~16 rays a pixel over 32 frames for half a ray a
frame, but it adds the carrying of the earlier frames' samples, 2 × 2 rays where they are missing
and a larger patch ([Reuse](#reuse)).

*(In Isaac Sim `iterate`, passing `--subframes 1` pushes past 50 fps; in Blender `iterate`,
keeping `--render-scale 1.0` is faster than `0.5` on an RTX 5080 because CPU bicubic upscaling
adds more time than EEVEE saves on the cropped target box.)*

**At 1080p.** The commands of the starting configuration (your asset as in §4: `--asset`,
`--target-usd`); native Windows server first (fastest), then Linux / WSL:

    # Windows native server (fastest: SharedMemory + 1-frame pipeline on by default)
    # Products on NTFS or exposed from WSL via \\wsl.localhost\<distro>\...

    # MuJoCo
    C:\path\to\mujoco-venv\Scripts\python.exe examples\mujoco_render_target.py ^
        --output runs\mujoco-1080p --preset iterate --width 1920 --height 1080 ^
        --globe D:\earth\globe-2026-09-22 --tiles D:\earth\tiles-2026-09-22 ^
        --server-python C:\path\to\server-venv\Scripts\python.exe --compose --compose-scale 1 --drop-raw

    # Blender
    "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup ^
        --python examples\blender_render_target.py -- --output runs\blender-1080p ^
        --preset iterate --width 1920 --height 1080 ^
        --globe D:\earth\globe-2026-09-22 --tiles D:\earth\tiles-2026-09-22 ^
        --server-python C:\path\to\server-venv\Scripts\python.exe --compose --compose-scale 1 --drop-raw

    # Isaac Sim (iterate and production turn --drop-raw on with --compose)
    C:\isaacsim\python.bat examples\isaac_render_target.py ^
        --output runs\isaac-1080p --preset iterate --width 1920 --height 1080 ^
        --globe D:\earth\globe-2026-09-22 --tiles D:\earth\tiles-2026-09-22 ^
        --server-python C:\path\to\server-venv\Scripts\python.exe --compose --compose-scale 1

    # Linux native (or Windows with a WSL server; examples):
    # Blender
    blender -b --python examples/blender_render_target.py -- --output runs/blender-1080p \
        --preset iterate --width 1920 --height 1080 \
        --globe ~/earth/globe-2026-09-22 --tiles ~/earth/tiles-2026-09-22 \
        --server-python ~/venv/bin/python --compose --compose-scale 1 --drop-raw
    #   the limb in view: add --compose-supersample 2 --compose-supersample-where grazing
    #   results and videos to keep: --preset production
    #   Cycles at 128 samples, the exact Earth: --engine cycles --samples 128 --no-render-box \
    #       --earth-quality exact

    # MuJoCo (--earth-quality exact: the exact Earth)
    python examples/mujoco_render_target.py --output runs/mujoco-1080p \
        --preset iterate --width 1920 --height 1080 \
        --globe ~/earth/globe-2026-09-22 --tiles ~/earth/tiles-2026-09-22 \
        --server-python ~/venv/bin/python --compose --compose-scale 1 --drop-raw
    #   the limb in view: add --compose-supersample 2 --compose-supersample-where grazing
    #   results and videos to keep: --preset production

    # Isaac Sim (iterate and production turn --drop-raw on with --compose)
    C:\isaacsim\python.bat examples\isaac_render_target.py --output runs\isaac-1080p ^
        --preset iterate --width 1920 --height 1080 ^
        --globe ~/earth/globe-2026-09-22 --tiles ~/earth/tiles-2026-09-22 ^
        --server-python ~/venv/bin/python --compose --compose-scale 1
    #   the limb in view: add --compose-supersample 2 --compose-supersample-where grazing
    #   results and videos to keep: --preset production

The fields of view default to 50° (Blender, Isaac Sim) and 60° (MuJoCo): `--hfov-deg`.
`--compose-scale 0.5` traces a quarter of the Earth's rays: faster, the limb in steps that
change from frame to frame.

**What `--drop-raw` discards.** With `--compose`, no raw frame (`.npy` RGBA; nor MuJoCo's depth)
is written: only the composed images and `run.json` stay. Blender and MuJoCo drop them when it is
given; Isaac Sim with either preset and `--compose` (`--no-drop-raw` keeps them). Without the raw
frames `examples/compose.py` cannot compose the run again afterwards (it reads them), MuJoCo's
depth ground truth is gone, and an Isaac Sim run cannot be resumed from its answers. Keep them
when you need any of these (leave `--drop-raw` out; Isaac Sim: `--no-drop-raw`).

**What actually ran.** A preset asks; the machine decides:

- **The Earth's server.** The examples start `orbital-earth serve` on its default backend,
  `auto`: the warp kernel where it can run (Warp importable in the server's Python, a CUDA
  device, the renderer's settings supported by the kernel), else PyTorch, with no error. On
  PyTorch the realtime Earth asked for becomes the exact one, with a warning (`backend auto:
  torch (<reason>), with its own jitter and the exact quality`); an exact Earth falls back
  without one. The Earth then takes an order of magnitude longer a view (README, GPU memory
  and speed).
- **Blender.** Cycles' OptiX denoiser (the default `--denoiser`) becomes OpenImageDenoise where
  there is no OptiX GPU, or with `--cpu` (said on the console).
- **Checking it.** Once its renderer is built, the server writes `orbital-earth server: warp
  backend` (or `torch backend`) on its standard error, which the engine inherits: the engine's
  console, or `<output>/blender.log` for `examples/orbit_target_video.py`; the fallback's
  warning, if any, comes before it. `run.json` records neither the backend nor the quality that
  ran (Isaac Sim's records the quality asked for, `earth.quality`): keep that log with the run.
  Before a run, `python -c "import torch, warp; print(torch.cuda.is_available())"` in the
  server's Python checks the first two conditions, not the third: only the server's line says
  which backend ran. `--timing` puts each step's stages, the server's too, in its answer.

**Videos.** `--preset production` (the three engines) is for a video of a satellite to keep,
made for the Earth's stability (the flicker above), with `iterate`'s render of the satellite
(Blender's EEVEE) and the realtime Earth. **`examples/orbit_target_video.py`** films a shot
with it: it runs the Blender example with `--preset production`, the shot's `--compose-scale 1
--compose-supersample 2` (2 × 2 rays in every pixel), `--environment-every 1`, `--drop-raw`
unless `--keep-raw`, and the preset's reuse unless given `--server-reuse none`. Its
`--server-vram`, when given, wins over the preset's 13 GB, and its
`--server-handover single` over the server's `prefetch` (on 24 frames that change patch, the
card's peak 9.9 GB against 12.6 GB: Choosing a preset); 1280 x 720 by default (`--width 1920
--height 1080` for 1080p).

Without an engine, `examples/render_orbit.py` (README, Videos) renders the Earth alone:
`--renderer exact` (the default, PyTorch) or `--renderer fast --quality realtime` (the warp
kernel).

**ffmpeg and libx264.** `examples/orbit_target_video.py` and `examples/compose.py --video`
encode with ffmpeg's libx264 and no other encoder: `orbit_target_video.py` stops once every frame
is rendered if ffmpeg cannot (run it again: the rendered frames are skipped; its x264 options,
`--crf` and `--x264-preset`, formerly `--preset`, still accepted, are not Blender's `--preset`), and
`compose.py` makes no video when ffmpeg is not on the PATH. `examples/render_orbit.py` falls back
to libx264 when NVENC does not work. Some ffmpeg builds have no libx264; this exits with 0 where
it encodes:

    ffmpeg -hide_banner -loglevel error -f lavfi -i testsrc=size=256x256:rate=1 -frames:v 2 -c:v libx264 -f null -

### Reuse

`--preset production` has the server reuse the Earth's rays from frame to frame
(`--server-reuse world --server-reanchor whole` in the three examples, `orbital-earth serve
--reuse world --reanchor whole`, `EarthRenderer(reuse="world", reanchor="whole")`; the warp
backend only, else the requests' supersampling, with a line on the server's standard error).
`--server-reuse none`, the default and `iterate`'s, renders each frame afresh, the same to the
bit as without the option (checked on a sequence that changes patch).

**What it does** (`orbital_earth/fast/reuse.py`). Each frame traces one ray for every two pixels,
not through the pixels' centres but through a lattice anchored to the ground: 32 classes of
offsets, one a frame, so that over 32 frames each pixel's ground is sampled at 16 points. A frame
is the last 32 frames' samples carried to its pixels through the ground they hit, weighted by a
tent around each lattice point taken in this frame's pixels (the lattice, fixed on the ground,
spreads or crowds in the image as the perspective changes). Two things the older samples miss are
put right:

- *The clouds' parallax.* A cloud is not on the ground, and a camera further back on the course
  saw it over another point of it. Each sample keeps the height of what it saw, and a pixel's
  older samples are looked up where their cameras saw that height.
- *The light's lag.* The air's light and the clouds' change with the direction of view, and the
  samples are half a ring old on average. When a class comes round again its new samples lie on
  the ground points of the ones they replace: their difference is the change over 32 frames,
  averaged over tiles of 32 px (the ground and the clouds apart) and added over the samples'
  mean age.

Where the history cannot hold, the frame's own rays (production's sub-rays, each its own jitter):
2 × 2 a pixel in the 40 pixels of space around the Earth, on the last ground before the limb (the
cosine of the incidence under 0.02, blended into the reuse up to 0.04) and on the ground just
uncovered (behind a vehicle that moved, at the frame's border: a history under half of a full
one); 4 × 4 within 5 pixels of the Earth's edge. The list of those pixels stays on the GPU, its length
included: a ray a pixel of the image is launched, whose threads past the list return at once (and
the pixels past that many rays, in a second pass), so that the server does not wait for the frame's
queue to know how many there are.

Production's render (2 × 2 rays in every pixel) serves a frame that cuts: its view moved more than
8 pixels since the last (at 1920 x 1080 or less; in a larger image as many times more: 16 at 4K, the
same move of the camera), its light changed (the Sun moved more than 0.0021° in the Earth's frame
since the last frame, the hour about 0.5 s further, or the night side's emissions switched; the
camera's exposure is applied after the Earth's radiance and needs no cut), or the image's size or
its intrinsics did (another camera's, a zoom). After it the samples start afresh: with
`--server-reanchor whole`, production's, their 32 classes in the next frame, one ring of samples;
with `spread`, the server's default without the preset, 2 classes a frame into a second ring while
production's render serves, 15 frames. A cut right after a cut (two cameras alternated under
one sequence's name, a zoom or a view that jumps every frame) has production's render serve alone, nothing
built for a view the next frame leaves: the reuse holds one view's history. Production's render
also serves while the ground worth reusing is under 2 % of the frame (over 2.5 % to leave it).

The lattice is anchored again when it has deformed past 0.2 (a lattice ~1.22 times coarser or
finer than this frame's pixels) or when more than 1 % of the ground in view lies off its tables.
Only the new samples are then taken on the new lattice, and the older ones stay where they are
until they leave the ring: no frame renders more than its own class, and there is no slower step.

**Measured**, the Earth alone, in the renderer, 24 frames after 16 of warm-up at 1920 x 1080 (the
last row 36 after 40, at 1280 x 720), against 8 × 8 rays a pixel; the mean error and the flicker
(the root mean square of the second difference in time of the difference to the reference) in
8-bit levels over the whole frame; the frame's time with the GPU synchronised, the median;
`production` without the reuse first, then with it (`whole`); 2026-12-23, an RTX 5080, against
references whose clouds' march is converged as well:

| view | px a frame | error | flicker | time |
|---|---|---|---|---|
| 73.7° lens, limb in view, day, 30 frames a second | 0.6 | 0.41 / 0.25 | 0.70 / 0.53 | 33 / 13 ms |
| the same, 0.1 s a frame | 1.8 | 0.41 / 0.33 | 1.60 / 0.85 | 33 / 14 ms |
| the same, 0.25 s a frame | 4.8 | 0.41 / 0.55 | 2.09 / 1.73 | 33 / 13 ms |
| the same, the terminator | 0.6 | 0.49 / 0.34 | 1.42 / 0.68 | 50 / 15 ms |
| the same, night | 0.6 | 4.58 / 4.55 | 2.05 / 2.03 | 39 / 14 ms |
| 40° lens, the twilight limb | 0.3 | 0.05 / 0.05 | 0.27 / 0.22 | 28 / 12 ms |
| 40° lens, 15° down, turning about a target | 6.5 | 0.22 / 0.15 | 1.88 / 0.98 | 20 / 10 ms |
| the same, 30° down | 6.5 | 0.36 / 0.33 | 1.96 / 1.21 | 40 / 15 ms |
| the same, 50° down (no limb) | 5.7 | 0.18 / 0.26 | 0.63 / 0.78 | 26 / 10 ms |
| `examples/orbit_target_video.py`'s shot, 1280 x 720 | 0.4 | 0.58 / 0.30 | 0.85 / 0.60 | 21 / 9 ms |

Over 260 frames of the 30° and the 50° views the error was 0.34 and 0.27 (production's without
the reuse 0.34 and 0.17) and the flicker 1.20 and 0.78 (1.87 and 0.60), level over the run (each
third within 20 % of the whole), and no frame took over 17 ms, the new anchors' included.

Live, `--preset production` in MuJoCo with the tiles, 300 steps in advance (`--drop-raw`, the first
3 left out, one run of each) at 1920 x 1080 with a camera of 40°: 57 frames a second against 44 with
`--server-reuse none` looking 15° down, 42 against 20 looking 50° down.
`examples/orbit_target_video.py`'s shot (Blender, 1280 x 720, its first 240 frames, two runs of
each): 17-18 ms a frame against 27-28.

**Where it gains less, or not at all.** The faster the view moves over the ground, the older the
direction the samples were seen from: at 0.25 s a frame, and in a view that turns fast over ground
without the limb (50° down, above), the error is over production's without the reuse, 0.55
against 0.41 and 0.26 against 0.18 levels. With frames further apart in time keep
`--server-reuse none`. Two cameras under one sequence's name (or alternated on one renderer) are a
cut each frame: production's render serves them, the same images as without the reuse and no gain.
Give each its own name ([Several cameras](#several-cameras)). A cut costs more than production's frame: with `whole`, the frame after it
renders the 32 classes, ~240 ms at 1920 x 1080 in the 50° view; with `spread`, the 15 frames from
it take production's rays and 2 classes, 64-99 ms (one of them 144).

**Larger images.** At 3840 x 2160, the 40° lens turning about a target at 0.1 s a frame (13 and
11 pixels a frame), against 6 × 6 rays a pixel, `production` without the reuse first, then with it:
15° down, error 0.13 / 0.15, flicker 1.15 / 0.93, 57 / 26 ms; 50° down, 0.18 / 0.26, 0.68 / 0.78,
73 / 28 ms; the terminator (slower), 0.32 / 0.34, 0.98 / 0.71, 158 / 41 ms (2026-12-23).

**Memory.** The samples take ~570 MiB at 1920 x 1080: one ring with `whole`, production's, two
with `spread`. Beside Isaac Sim, 1120 steps at 1080p with the tiles and the server's handover
`prefetch` (production's), the memory sampled every second (Windows' counters; with 2.0.0, whose
samples took ~650 MiB): the card's peak 15.2 GB of its 15.9 with production (1.9 GB of other programs
before) and 13.8 GB with `--server-reuse none` (1.8 GB before), the server's 10.5 against 9.5 GB.
The card's peak came with the change of patch, two patches held a moment, and left 0.75 GB of it
free; Isaac Sim's shared memory stayed at 0.9 GB and nothing moved to it. With `--server-reanchor
spread` (the server's 11.1-11.2 GB) the card peaked at 15.1-15.3 GB, and in one of three runs,
which needed one more patch before the first was let go, the server's memory spilled into shared
memory (0.5 GB) and 224 of its steps took over 1 s (up to 17 s). With a heavier Isaac Sim scene,
`--server-handover single`: one patch at a time, about 3 GB less at the peak (without the reuse
10.3-10.7 GB against 13.5-13.8) for a pause of 1.8-2.0 s at each change of patch ([Choosing a
preset](#choosing-a-preset)).

## 1. Steps: the simulation sends, the engine renders

A step is the state of the scene at one frame, one JSON object (`orbital_earth/steps.py`):

```json
{"name": "frame0007",
 "utc": "2026-09-22T22:20:00.7Z",
 "frame": "eci",
 "target": {"position": [x, y, z], "velocity": [vx, vy, vz], "quaternion_wxyz": [w, x, y, z]},
 "camera": {"position": [x, y, z], "quaternion_wxyz": [w, x, y, z]}}
```

- Positions in metres, the velocity inertial (m/s), all in `"frame"`: `"eci"` (J2000, as
  `orbital_earth.frames`) or `"ecef"`. The quaternions give the body's axes in that frame; the
  camera looks along its −Z with +Y up (the OpenGL, Blender, MuJoCo and USD convention).
- With `"frame": "stage"`, the target's attitude and the camera are given directly in the
  target's LVLH frame (the camera in metres from the target, or as a 4 × 4 `world_from_camera`),
  and the target's position and velocity in `"target_frame"` (`"eci"` or `"ecef"`).

Each example takes them with `--steps`:

- `--steps steps.jsonl`: a file, one step per line (a simulation run beforehand);
- `--steps -`: the standard input, one step at a time as the simulation writes it. After each
  step the engine answers on its standard output with a line `ORBITAL_EARTH_REPLY {json}`: the
  paths of the frame (`rgba`, the linear colour and alpha), its depth (MuJoCo), its composed
  image (`composed`, with `--compose`), its `gain`, `k_rgb` and the sunlight it received. A
  line `{"op": "quit"}` ends it.

`orbital_earth.client.EngineSession` runs an engine this way from your simulation:

```python
from orbital_earth.client import EngineSession

engine = EngineSession(["python", "examples/mujoco_render_target.py", "--output", "runs/sim",
                        "--steps", "-", "--globe", "...", "--compose"])
while running:
    step = my_simulation.state_as_step()       # the dict above, from your own dynamics
    answer = engine.render(step)               # the engine renders it and answers
    image = load(answer["composed"])           # what the camera sees, the Earth behind
    my_simulation.control(perceive(image))     # your perception and control decide the next
engine.close()
```

`examples/closed_loop.py` is this loop, complete: the camera starts pointed 7° off the target
and corrects its pointing from each image (the target's centroid); in four steps it is within
0.4°, with MuJoCo or Isaac Sim behind it. Without `--steps`, the examples render a scripted
stand-in for a simulation (`orbital_earth.steps.demo_steps`: a circular orbit, a tumbling
target, a camera closing in along the V-bar); `python -m orbital_earth.steps` prints its steps.

## 2. The stage: your engine's world placed on the Earth

Engines work in a local Cartesian world in metres; orbital-earth works in ECEF (WGS84). The
link is a rigid transform, `world_to_ecef` (4 × 4): the stage's origin and axes in ECEF
(`orbital_earth.stage.StageFrame`, NumPy alone, so it imports in Blender's, MuJoCo's or Isaac's
Python).

The examples render each step in **the target's LVLH frame at that step** (`Step.stage`): its
origin at the target, X along the velocity, Z to the zenith, Y completing the right hand. The
target sits at the origin with the step's attitude, the camera where the simulation put it. A
manoeuvre of the target moves the stage with it (the next step's position and velocity), a
manoeuvre of the servicer moves the camera; every frame gets its own `world_to_ecef` in
`run.json`, and orbital-earth renders the ground moving below. The Earth is below (−Z); at
420 km its limb is ~20° below the horizontal plane.

```python
from orbital_earth.stage import StageFrame

stage = StageFrame.lvlh(position_ecef, velocity_ecef)   # or StageFrame.enu(lat, lon, alt)
stage.world_to_ecef   # 4 x 4, what run.json stores
stage.sun(utc)        # unit vector to the Sun, in the stage
stage.nadir()         # unit vector to the Earth's centre, in the stage
```

**Cameras.** Pose matrices are `world_from_camera` (4 × 4), the camera looking along its −Z.
The intrinsics are a pinhole matrix `K` in pixels; `orbital_earth.stage.intrinsics(width,
height, hfov_deg)` builds it centred. Match it in the engine: Blender sensor fit HORIZONTAL and
lens = sensor width / (2 tan(hfov / 2)); MuJoCo `fovy` the vertical field of view; USD focal
length and apertures in tenths of a scene unit.

## 3. Light in the Earth's units, from the step's state

The Earth and the object must share one exposure, so orbital-earth renders the Earth in the
pixel units of your engine's light. The link is one number per channel, `k_rgb`: **the pixel
value of a white Lambertian panel square to the Sun, per unit albedo**. Each example measures
it: a grey Lambertian panel (albedo 0.5) facing the Sun light, rendered alone, its centre value
divided by 0.5. Cycles with a sun lamp of strength π gives k ≈ 1.000; MuJoCo with a light
`diffuse` of 0.8 gives 0.800.

**The Sun.** Every step, the engine's distant light points along `stage.sun(utc)` (Blender's
sun lamp and USD's `DistantLight` shine along their −Z; MuJoCo's `light.dir` is the way the
light travels, `−sun`), with the solar disc's 0.53° for soft shadow edges.

**Eclipses.** In low orbit an object spends about a third of each orbit in the Earth's shadow.
Every step the examples scale their sun by `orbital_earth.eclipse.sunlight_approx(position,
sun)` (NumPy alone): the solar disc cut by the Earth and seen through the air, dimmed and
reddened, 0 in the umbra. It reads a table of the full model (`orbital_earth.sunlight`, with
PyTorch) and follows it to 0.0044 at worst over 800 random penumbra cases from 180 km to
40 000 km (`validation/eclipse.py`, which holds it to 0.013; `tests/test_eclipse.py` runs 120
of them). `run.json`
records it per frame (`sunlight_rgb`).

### Earthshine, made in the loop

The Earth lights the object's faces turned towards it with up to ~30 % of the Sun's
irradiance; in low orbit it is the main light on the dark side. orbital-earth renders it as an
equirectangular HDR map: the light arriving at a point from every direction (Earth, clouds and
air, without the solar disc). A map is the Earth seen from one place at one instant, and the
object does not stay there: it moves 7.7 km a second, what is below changes, and in the shadow
the Earth below turns dark. So the examples have the maps made **in the loop, for the state of
the step**, by `orbital-earth serve` (`orbital_earth.server`), a process that keeps orbital-earth
loaded and answers requests on its standard input:

- the engine starts it (`--globe`, `--server-python`; on Windows through WSL, where PyTorch runs
  several times faster: `orbital_earth.client.EarthServer`), with at most `--server-vram` GB of
  the GPU (default 8: the rest stays the engine's; the tiled Earth at 1080p needs more than 6);
- every `--environment-every` seconds of the steps' time (default 1 s; 0: every step) it asks
  for the map at the step's target, in the step's stage axes, and lights with it until the next
  (a map takes ~0.08 s at 256 × 128 once the server is warm, the first one ~20 s);
- the maps after the first are made **in parallel with the engine**: asked for at the step
  that is due, while the engine renders it, and used from the next step (one step late: 0.1 s
  of the steps' time at 10 steps a second, against the second a map is kept). **Ask for the
  maps' floats in the server's answer** (MuJoCo's `--environment-raw`, Isaac's default): the
  server then writes the map's files behind its answer, and its request in the step takes
  10.5–13.7 ms against 20–38 ms (the `.hdr` written through `/mnt/c` in the request, measured
  at 1080p with MuJoCo);
- nothing is planned ahead: whatever the simulation does next, the next map is made for it.

Through a sunset (70 s at 2 frames a second, a map a second) the Earth's light on the target
falls from 3.4e-4 to 5.7e-5 of the Sun's, frame after frame. Each engine rescales the maps to
its own light by `k_rgb / k_server`:

- **Blender:** the map is the world shader (orbital-earth's latlong layout is Blender's own, no
  rotation). `--check-earthshine` renders a Lambertian panel facing nadir, ahead, left, behind
  and right under the world alone against the integral of the map: within 0.4 %.
- **MuJoCo:** its rasteriser has no environment lighting and draws 8 lights. For every map the
  example fits seven directional lights plus an ambient term to the irradiance the Earth gives a
  face in every direction (non-negative least squares over 400 directions), their directions
  chosen for that light: the nadir and a ring 40° below the horizontal when the light is broad
  (the lit disc, the night side), or the strongest of 96 candidates when it is narrow (at sunset
  only the lit limb, low on one side, still shines). `--check-earthshine`, panels in 14
  directions: worst 8.0 % in daylight, 7.8 % at night, 1.2 % at sunset.
- **Isaac Sim:** the map is a dome light turned 180° about Z (Isaac's layout), hidden from the
  camera, calibrated on a panel. The server's file is the texture as it is: its units become
  the light's through the dome's colour and intensity (RTX scales a dome by its colour per
  channel as by its texture, to 0.1 %), and the brightest face is computed in a thread as the
  map arrives, so the step that takes a new map costs no more than the others. RTX draws one
  dome light (with several, the last defined wins) and lights with a new texture within the
  capture that follows (measured at the start: single updates are added if not). RTX's diffuse is weighted by Fresnel, which
  limits the match to ±2.5 % (see the README's Earthshine section). Measured on panels against
  the map: within 1.9 % in daylight, 2.3 % at night (1e-8 of the Sun); at sunset, when the light
  is a thin lit limb, RTX gives a face turned to it 8–14 % less (1024-pixel maps, the default;
  22 % with 512).

**8 bits and half floats.** MuJoCo writes 8 bits and Isaac's `HdrColor` is half float; in the
Earth's shadow the light falls by up to ~10^7 (city lights, airglow, the moonlit Earth). Both
examples then raise every light of the step by a gain that brings its brightest face back to the
top of the range (up to `--max-gain`, 1e8), record it per frame (`gain`), and the composition
divides by it. At night over Hawaii the raw MuJoCo frame spans 0–0.43 for a radiance of ~1e-8
of the full Sun. Against the night Earth a satellite lit by it alone is a dark silhouette: its
faces return less than the Earth behind them sends.

Offline, `orbital-earth environment` makes one map and `orbital-earth environments --plan`
makes a series from a plan (`orbital_earth.stage.write_environment_plan`, `EnvironmentSeries`)
for runs whose trajectory is known beforehand.

## 4. Your assets

### Blender

    blender -b --python examples/blender_render_target.py -- --output runs/my-sat \
        --asset my_satellite.glb --globe ~/earth/globe --server-python ~/venv/bin/python

`--asset` imports by file extension (`.glb/.gltf`, `.obj`, `.fbx`, `.stl`, `.usd/.usdc/.usdz`,
`.abc`, `.blend`) under an empty, "Body", child of the "Target" empty posed every step.
`--asset-scale` turns your units into metres (0.001 for millimetres) and `--asset-rotation X Y
Z` (Euler XYZ, deg) turns the asset's axes into the target's body axes of the steps (e.g.
`-90 0 -90` takes a model's +Y to the body's -Z and its +Z to the body's +X). Blender's
importers turn glTF's and OBJ's Y-up into Blender's Z-up. A `.blend` is appended: its objects
that render, with their materials and packed textures as they are in the file (its cameras and
lights are left out; textures it does not pack must sit where it says). `--resume` skips the
steps already done in `--output` (an interrupted run goes on; the in-loop exposure starts again
from the first new frame), `--cpu` renders and denoises on the CPU, leaving the GPU alone, and
`--drop-raw` (with `--compose`) keeps only the composed images: no raw RGBA (`.npy`, 14.7 MB
at 1280 x 720) is written (nor, with `--eevee-render`, each step's EXR kept; `run.json` still
lists the frames). Keep the Principled BSDF: metallic foil (MLI) reflects the Earth through the
world shader. The frames are scene-linear floats (view transform Standard; where a render is read
through a file, a 32-bit EXR, RLE, lossless); do not bake AgX or Filmic into the frames.

**Several vehicles** (a formation, a crossing) render in the same
scene from the steps' `"objects"`, each hiding and shadowing the others:
[blender-multisatellite.md](blender-multisatellite.md) (the format, what is refused, what is
written; `python -m orbital_earth.steps --crossing 3` writes a ready-made crossing).

In the loop (`--compose`) the Earth is asked for when the step arrives, so the server renders it
while Blender renders the target. The frame is read back once, in memory: Cycles' render result
as Cycles hands it to Blender (no EXR written and read back: the same floats, 17–40 ms less a
step), EEVEE's drawn as the viewport draws it (below). Only the box the target's alpha covers is
sent, premultiplied as Cycles renders it (the `.npy`, straight, is made and written in a
thread), and the server writes the composed PNG behind its answer (`--compose-png`: before it).
`--earth-quality realtime` asks the server for its approximate Earth (no shorter step measured:
the Earth is rendered while Blender renders). A new map of the Earth's light is copied into the
world's image after the step's answer; Cycles' next render rebuilds the world's importance map
(how it samples the world's light), kept at 256 x 128: ~5 ms, where Cycles' automatic size
(4096 x 2048 for this map) took 0.13–0.2 s, the step with a new map every step 0.28 → 0.07 s; the
earthshine on a panel the same (`--check-earthshine`: 0.3 %, 0.4 % at the automatic size).
Cycles is asked for no copy of the frame before denoising (Blender's "Noisy Image" pass, unused:
35 ms less at 1080p with OptiX, 23 with 128 samples; the image the same). `--timing` adds each
stage's time (ms) to the answers.

`--preset` sets the render as a whole (each setting still overridden by its own
option; which to use: [Choosing a preset](#choosing-a-preset)):

- **`--preset iterate`, the default and where to start** (developing, iterating, closed
  loops): EEVEE drawn off screen, 4 samples, only the target's box, and the server's realtime
  Earth (`--earth-quality realtime`). Jason-3 at 1920 x 1080 over the tiled Earth: the
  satellite 29.5 dB in sunlight and 36.7 dB in eclipse from Cycles' at 128 samples with the
  exact Earth (below).
- `--preset production`, for results and videos to keep: `iterate`'s render with the composed
  Earth's rays reused from frame to frame (`--server-reuse world --server-reanchor whole`:
  [Reuse](#reuse)), 2 x 2 rays a pixel where they are not (`--compose-supersample 2`), and the
  whole Earth in view at the tiles' resolution (`--server-tiled-px 7168 --server-vram 13`: a patch
  of 31.5° instead of 18°). With
  one ray a pixel the clouds finer than the pixel flicker as the camera moves, and beyond the
  18° patch the global layer (2.6 km) and the end of the cirrus veil show. It needs `--compose`, and
  `--tiles` for the patch: without them it still runs, with a warning saying what does not apply.
  Its flicker, its speed and its GPU memory: [Choosing a preset](#choosing-a-preset).

Cycles at 128 samples with the exact Earth, what `iterate` is scored against, is options alone:
`--engine cycles --samples 128 --no-render-box --earth-quality exact` (OptiX's denoiser on an
OptiX GPU, the whole frame: `--no-render-box` undoes `iterate`'s box).

What each setting trades:

- **Samples.** The denoiser cleans what the samples leave: fewer samples, smoother thin edges
  and textures (solar cells' grids). Below 32 the render shortens little: Cycles' fixed cost
  is ~8 ms a call, the rest is per pixel (1 sample at 1080p, not denoised, 57 ms; OptiX's
  denoiser ~55 ms at 1080p); in a box at half resolution 16 samples take 24 ms, 1 sample not
  denoised 11.5.
- **OptiX's denoiser** (NVIDIA's), the default on an OptiX GPU (`--denoiser oidn`, `--cpu` or no
  OptiX device: OpenImageDenoise, on the GPU or the CPU): ~50 ms less a step than
  OpenImageDenoise at 1080p; against 128 samples as close as OpenImageDenoise at 32 (39–55 dB),
  slightly different in the details.
- **`--render-box`** renders only the box the target's bounds project to (a margin of 8 pixels):
  the same samples, the alpha identical, but the denoiser sees the box alone, ~4 % mean colour
  difference on the target at 8 samples. The time follows the target's size in the frame.
- **`--render-scale 0.5`** (or 0.25) renders the frame at that fraction of the resolution and
  upscales the part the target covers (Catmull-Rom, premultiplied, the alpha with it): softer
  edges and textures (with the box, 16 samples and OptiX: 30 dB in sunlight).
- **`--engine eevee`** (Blender's rasteriser): shadows from shadow maps, not traced rays; the
  Earth's light (the world) casts no shadows and the metal reflects it from a probe of the world
  (and the target's own parts in screen space); no multiple bounces. Largest differences when the
  Earth's light dominates (eclipse, low Sun). It is drawn as Blender's viewport draws it
  (`gpu.offscreen`, the viewport's rendered shading, all its samples in one draw) into an off
  screen buffer that only grows: the same image as its render (63–113 dB on the composed frames
  of a 30-step sequence), the render at 1080p 134 → 45 ms, its box 82 → 35 ms. A new map of the
  Earth's light is drawn once ahead (EEVEE's first image after a change of the world is wrong).
  `--eevee-render` uses Blender's render instead (through an EXR). At 16 samples it looks as at
  64; 8 and 4 (iterate) change little. EEVEE keeps its light probes and buffers in
  half floats, which lose radiances under ~6e-5: in eclipse the target's only light, the
  Earth's night side (~1e-7), was lost (the target black, with a red speck from EEVEE's ray
  tracing). Its lights (the sun lamp and the world) are scaled by a power of two that brings the
  brighter to ~1 and the pixels divided back: the eclipse like Cycles' (36.7 dB against Cycles
  128, 29.8 before), the image in sunlight the same.
- **The asset's meshes joined.** Its plain meshes (no modifiers, shape keys, constraints,
  animation or children) are joined into one object on import (`--keep-objects`: as they come):
  Blender's update of the scene after the target moves follows the number of objects (Jason-3's
  247: 9.4 ms with EEVEE, 0.4 joined; Cycles at 128 samples with the exact Earth 328 → 274 ms
  a step), the image the same (47 dB against the parts with EEVEE, its samples' noise).

### MuJoCo

    python examples/mujoco_render_target.py --output runs/my-sat --asset my_satellite.xml \
        --globe ~/earth/globe --server-python ~/venv/bin/python

- **An MJCF file:** its bodies are attached under the target body with their meshes, textures
  and materials (`MjSpec.attach_body`, prefixed `asset/`), its free joints removed.
- **An `.obj` or `.stl` file:** one mesh geom (`--asset-scale` to metres). MuJoCo reads the
  mesh's coordinates as they are (no Y-up conversion): turn a Y-up mesh in your MJCF.
- **Poses.** The target and the camera are mocap bodies posed by the steps. Bodies of your own
  under the target (an arm, appendages) can still be simulated by MuJoCo between steps.
- **Ground truth.** Every frame's `<name>-depth.npy` holds the depth in metres (inf where there
  is nothing); `run.json` the stage, the camera, the target's attitude and the light.
- **Alpha** comes from the segmentation, rendered at s × s pixels a pixel (`--supersample`,
  default 2); colour is averaged over the covered sub-pixels only. Keep the Sun's `diffuse`
  below 1 (default 0.8) so that bright faces do not clip in 8 bits.
- **Speed.** Only the box the target's geoms can cover is read back from OpenGL and reduced
  (the same frame to the bit). `--drop-raw` (with `--compose`) keeps only the composed images
  and `run.json`: no frame nor depth `.npy`, only the target's box sent to the server, and each
  step answered without waiting for files. `--earth-quality realtime` asks the server for its
  approximate, faster Earth (the default, with `--preset iterate`; `--earth-quality exact`: the
  exact one). The times: [Choosing a preset](#choosing-a-preset).
- **Presets.** `--preset iterate`, the default, is where to start: the server's realtime Earth, the
  same render. `--preset production`, for results and videos to keep: the same render with the
  composed Earth's rays reused from frame to frame (`--server-reuse world --server-reanchor
  whole`: [Reuse](#reuse)), 2 × 2 rays a pixel where they are not (`--compose-supersample 2`)
  and, with `--tiles`, the whole Earth in view at the tiles' resolution (`--server-tiled-px 7168
  --server-vram 13`). It needs
  `--compose`, and `--tiles` for the patch: without them it still runs, with a warning saying what
  does not apply. Which to use: [Choosing a preset](#choosing-a-preset).
- **The lights of a new map** are fitted in a thread as the map arrives (30–100 ms measured at
  1080p) and used from the fourth step after the map's request, when the fit is done: no step
  waits for it, and the same steps give the same images. `--environment-delay STEPS` sets that
  count (1: from the next step, which waits for the fit). `--environment-no-wait` switches at the
  first step that finds the fit done instead, a step that depends on the machine. Over 66 steps
  of a night pass (realtime Earth) the composed images with `--environment-no-wait` differ from
  those with `--environment-delay 1` only on the 1–4 steps after each map, by at most 5 levels of
  255 on at most ~600 pixels of the target.
- **Several vehicles** render in the same scene from the steps' `"objects"` (the built-in
  satellite, `.obj`/`.stl` meshes or MJCF files; `--ids` writes each pixel's vehicle label):
  [multisatellite.md](multisatellite.md).

### Isaac Sim

    C:\isaacsim\python.bat examples\isaac_render_target.py --output runs\my-sat ^
        --target-usd my_satellite.usd --globe ~/earth/globe --server-python ~/venv/bin/python

The asset is referenced under the target prim, posed every step, in metres (set
`metersPerUnit` on your stage, or scale the reference). Use `UsdPreviewSurface` or MDL
materials. Isaac's Kit takes over Python's standard streams: the example reads the steps and
writes its answers on the process's own, so `--steps -` works as with the others.

**Several vehicles** render in the same RTX scene from the steps' `"objects"` (the built-in
satellite, USD files or URIs): [isaac-multisatellite.md](isaac-multisatellite.md). The scene
they build is checked with pxr on the CPU; rendering them with RTX has not been tested yet.

**Presets.** `--preset iterate`, the default, is **where to start**: 2 subframes of 4 samples, the
server's realtime Earth and, with `--compose`, `--drop-raw`. `--preset production`, for results and
videos to keep, is `iterate`'s render (`--drop-raw` with `--compose` too) with the composed Earth's
rays reused from frame to frame (`--server-reuse world --server-reanchor whole`: [Reuse](#reuse)),
2 × 2 rays a pixel where they are not (`--compose-supersample 2`) and, with `--tiles`, the whole
Earth in view at the tiles' resolution (`--server-tiled-px 7168 --server-vram 13`), the server's
handover its default,
`prefetch` (on 1120 steps at 1080p beside Isaac Sim, the card's peak 15.2 GB of its 15.9;
`--server-handover single` where the card's memory falls short: 10.3-10.7 GB without the reuse,
for a pause of 1.8-2.0 s at each change of patch, [Choosing a preset](#choosing-a-preset)); it
needs `--compose`, and `--tiles` for the patch (without them it still runs, with a warning saying
what does not apply).
A finer render of the satellite, 16 subframes of 1 sample, with the exact Earth and the raw frames
on disk, is options alone: `--subframes 16 --spp 1 --earth-quality exact` (with `--compose`,
`--no-drop-raw`). Options given explicitly win over the preset (which to use: [Choosing a
preset](#choosing-a-preset)). At 1080p with the Earth composed (`--compose-scale 1`, the tiled
product behind), on a 30 fps sequence (90 steps around a satellite turning 10°/s, 15 m away,
`--drop-raw`: the step's median and 90th percentile), against 64 subframes with DLAA (the
satellite's box, three states of light):

| | step | PSNR vs 64 subframes (high sun / low sun / eclipse) |
|---|---|---|
| `--preset iterate` | 0.043–0.045 s (p90 0.049–0.051 s) | 32.0 / 32.3 / 34.5 dB |
| `--subframes 16 --spp 1 --earth-quality exact` | 0.100 s (p90 0.110 s) | 40.3 / 34.8 / 35.4 dB |
| `--preset iterate --compose-scale 0.5` | 0.034 s (p90 0.037 s) | 34.4 / 32.3 / 34.7 dB |
| the same, `--subframes 1 --spp 8` | 0.031 s (p90 0.035 s) | 33.8 / 31.9 / 33.2 dB |

The steps compare these settings on this sequence: they are not a rate sustained over a run
(the starting configuration's: [Choosing a preset](#choosing-a-preset)). The PSNR is scored on runs of the same settings with the raw frames on disk (the eclipse's
satellite needs the HDR frame), on the examples' 5 fps trajectory; there the step varies more
between runs (iterate 0.036–0.067 s, 16 subframes with the exact Earth 0.140 s: the server's
work depends on how far the view moved). RTX is stochastic: two runs of 64 subframes differ as well (49 dB), and 2
subframes right after a jump of the scene vary by ~3 dB between runs (the high sun's 32.0 dB
here, 35.4 dB in another run), so these compare settings rather than measure an error.
`--compose-scale 0.5` traces the Earth at half its rays, which changes it by ~2 levels of 255
and brings the limb out in steps that change from frame to frame (the examples' default is 1). A frame right after a jump of the scene (the sequence's first step, a
new state) lagged now and then, 1–3 a run at 1 subframe and once in 15 runs at 2, never along
the 30 fps sequence: the check below took it again.

**A capture** (`--capture direct`, the default) is `--subframes` updates of the app, a subframe
of RTX's real-time path tracer each, and 2 updates more: the frame of an update reaches the
annotator 2 updates later with Isaac's zero-delay settings, which the example sets. The latency
is measured at the start (the target moved sideways and back, its alpha's box after each
update) and recorded in `run.json`. Every frame is checked as well: its alpha's box must have
moved as the target's shapes' bounds, projected for the step and for the last frame, say it
should. A box still where the last frame's was is a frame that lagged, and one more update is
taken (recorded per frame as `updates`). `--capture replicator` takes Replicator's orchestrator
step instead (its own stale-frame test at the start, `--capture-steps`), 3 updates more than
the subframes; the images are the same.

An update costs ~4.5 ms at 1080p on an RTX 5080, nearly the same at 540p, and no RTX setting
measured moved it (DLSS's modes, one bounce, no indirect diffuse light, no caches, eco mode).
So a capture's floor is (subframes + 2) × ~4.5 ms and the read: ~28 ms at 4 subframes and
~83 ms at 16. In the loop, with the server's Earth rendered on the same GPU at the same time,
the capture takes 33–36 ms at 2 subframes, 43 ms at 4 and 91–111 ms at 16: each update
5.5–7 ms, and the frame's first use on the GPU waits ~10 ms more behind the Earth's work (34–39
ms of the GPU at `--compose-scale 1`, 11–14 ms at 0.5). The step is bound by the GPU's work as a
whole. The latency of 2 updates holds while the updates follow one another; after the script
waits, a frame can reach the annotator an update sooner. The updates after the subframes render
the same scene, so the frame read is still the step's own; reading it instead during the next
step's first updates (tried) gave some frames of the next step, and the next step's Earth then
held up the composition: slower as well. The app's own viewport is not rendered (it was a
second 1080p frame each update: 1.5–2 ms). `--spp` sets the samples a pixel per subframe
(`/rtx/rtpt/spp`): 4 cost about as much as 1, and at 4 subframes give +1.5 dB against the
reference; at 16 subframes they add nothing.

`--drop-raw` (with `--compose`) keeps only the composed images and `run.json`: no raw RGBA, and
each step is answered without waiting for its files (all on disk before the run ends); without
it every answered frame's `.npy` is on disk, so a run can be resumed from its answers. With it
the frame is read on the GPU (`--read`, auto) and only its box is copied for the server.
`--earth-quality exact|realtime` picks the server's estimator, and the maps of the Earth's light
come as floats in the server's answer (`--no-environment-raw` reads their files). `--aa` (dlss,
Isaac's default, dlaa, taa, fxaa, none), `--dlss-mode` and `--renderer pathtracing` (a
reference, seconds a frame) trade quality for time; `--timing` puts each step's stages in its
answer.

### Your own engine

Any renderer that gives linear RGBA for a camera pose works: read the steps
(`orbital_earth.steps.read_steps`), light the scene from each (`Step.stage`, `stage.sun`,
`sunlight_approx`, the maps of `EarthServer.environment` through `EarthLightLoop`), and write
the run folder with `orbital_earth.stage.RunWriter`:

```python
from orbital_earth.stage import RunWriter, intrinsics
from orbital_earth.steps import read_steps, reply

K = intrinsics(1280, 720, 50.0)
writer = None
for step in read_steps("-"):
    rgba = my_engine.render(step.stage, step.target_pose, step.world_from_camera)
    writer = writer or RunWriter("runs/mine", 1280, 720, K, step.stage, k_rgb=k_rgb)
    writer.add(step.name, step.utc, step.world_from_camera, rgba, frame=step.stage)
    reply(name=step.name, rgba=f"runs/mine/{step.name}.npy")
```

The contract (`run.json` plus one `.npy` per frame) is documented in `orbital_earth/stage.py`.
The colour is *not* premultiplied by the alpha; pixels where the Earth shows have alpha 0.

### Several cameras

A scene seen by several cameras in each step (an exterior view and the ones on the wrists of a
servicer's arms, a stereo pair, several sensors) is drawn by one server, or by one
`EarthRenderer`, that holds the scene once and a history for each camera:

- *Through the server*, a `sequence` for each camera, their requests in turn:

  ```python
  asked = {name: server.earth(poses[name], K[name], w, h, stage, utc, scale=1.0, supersample=2,
                              sequence=name) for name in cameras}
  for name in cameras:  # (the engine's frames of the step)
      server.compose(poses[name], K[name], w, h, stage, utc, rgba[name], k_rgb, scale=1.0,
                     supersample=2, sequence=name, dt=dt, earth=asked[name],
                     out=f"{name}/{step}.png")
  ```

  The exposure follows each sequence apart, as before. Sequences are a camera each while their
  requests come in turn (8 cameras at most); a new sequence that follows another (clip after clip)
  takes on its camera, so that clips one after another hold the memory of one. A camera not asked
  for in 600 requests is let go.
- *In a Python with PyTorch*, `renderer.for_camera(name)`: an `EarthRenderer` that shares the
  scene's globe, clouds and patches with `renderer` and keeps the rest to itself; the same one for
  the same name, `renderer.drop_camera(name)` to let go of it.

  ```python
  renderer = EarthRenderer(globe, tiles=tiles, backend="warp", quality="realtime",
                           reuse="world", reanchor="whole")
  for utc, cameras in steps:
      for name, camera in cameras.items():
          image = renderer.for_camera(name).render(camera, utc, supersample=2, as_tensor=True)
  ```

What is shared (`orbital_earth/cameras.py`):

- *The patch.* One box is assembled for the ground of all the cameras it can hold, and it moves
  on for all of them. A camera that looks elsewhere (the exterior one towards the limb, the wrist's
  straight down) holds a patch of its own, no wider than its ground, where the GPU's memory has room
  for it (1 GiB is left free for whoever shares the GPU); without the room, or with `handover`
  "single", the patch goes from one to the other, assembled again at each change, as it did in
  every step before.
- *The rays* (with the reuse). A camera first takes, from the samples the cameras before it drew for
  the same step, the ground it sees too, and traces its own only for the rest: its rays grow with
  the ground seen, not with the number of cameras. Cameras within 5 km of each other share
  where their pixels on the ground are alike (within a factor of ~1.35). The first camera of
  a step is the same to the bit as alone, and so is one that shares no ground.
- *The history.* A camera whose ground the others see nearly whole (95 %) is their guest: it keeps
  no samples of its own (~570 MiB less at 1920 x 1080 than a camera alone) and is drawn from
  theirs, with 2 x 2 rays a pixel where they miss some. As it turns away from them its own history
  is built two classes a frame, with no slow frame; if they go at once (let go, or a view that
  jumps) it starts as after a cut.

The ground's radiance is that of the first camera's point of view (a metre away from 400 km up).
Draw first the camera that sees most. What a camera does not share is its edge: the limb, the halo
of space around it and what a vehicle uncovers, whose rays are its own.

**Measured** through the server, a servicer's grasp at 1342 km in 60 steps 0.27 s apart: an exterior
view 50° off the vertical (2560 x 1440, 2 x 2 rays) and the two wrists' cameras, 1 m apart, that look
straight down (1280 x 720, 1 ray); the mean of the last 30 steps, 2026-12-23, an RTX 5080, the CPU
shared with other work:

| | ms a step | patches assembled |
|---|---|---|
| before, the three in turn | 8430 | 2 in every step |
| a sequence each | 179 | 2 in the 60 steps |
| the same with `--reuse world --reanchor whole` | 81 | 2 in the 60 steps |

Without the reuse the exterior view's 2 x 2 rays are 151 ms of the 179. In a run of the same three
with production's rays in all (1920 x 1080 the exterior), the GPU's work was 11.9 ms for the exterior
view, 6.7 for a wrist's and 3.9 for the other wrist's, which sees the same ground.

## 5. Composing

**In the loop** (`--compose`): after every frame the engine sends it to the server through
the pipe (half floats, no files: 16 MB at 1080p in ~0.013 s), which renders the Earth for the
engine's camera at the step's instant, composes the object over it in linear light and applies
the camera look on the GPU, with an automatic exposure that follows the sequence (metered
continuously through dawn and dusk, `look.sequence_white`, see [the model](model.md); a white
lagging by ~0.3 s at real speed, as a camera's, and by a few steps in a time-lapse; from the
second frame on it follows the metering of the frame before, made aside while the frame is finished: under a GPU shared with the engine its waits
cost the step nothing, 47 → 40 ms median at 1080p under a synthetic full load, and through a dusk
at 10 steps a second the white differs by at most 0.03 EV), and sends back the PNG, written as
`<output>/composed/<name>.png` and named in the answer. **All the Earth's rays are traced by
default** (`--compose-scale 1`); `--compose-scale 0.5` traces 4 × fewer, resampled to the
camera's size: faster, 2.2 levels of 255 away on average at 1080p, in the finest cloud detail,
and the limb in steps that change from frame to frame in a video. At scale 1 the Earth asked for ahead
leaves out the rays behind the opaque part of the target's frame before (eroded by 2 pixels)
and the composition traces those the new frame shows: the same frame to the bit, and with a
target covering a quarter of a 1080p view, 44 → 30 ms median a step under a synthetic full
load on the GPU (19.5 → 15–17 ms alone). `--compose-supersample 2
--compose-supersample-where grazing` spends the 2 × 2 rays only where the Earth is seen grazing
(the ground's incidence cosine under 0.3, or the rays passing within 10 km over it: near the
limb, where one ray a pixel aliases the ground squeezed into few pixels and the limb's edge) and
one ray elsewhere: those pixels as 2 × 2 everywhere to the bit, the others as 1 ray. With
Jason-3 at 20–30 m at 30 steps a second, 1080p, `--preset iterate`, a pass with the limb across
the frame (23 % of its pixels supersampled) 68 → 45 ms a step, against 2 × 2 everywhere 45.4 dB
(1 ray: 34.9 dB), at most 76 levels of 255 away (126) and a quarter of 1 ray's flicker; with no
limb in view it is 1 ray (by day 93 → 31 ms, 49.4 dB, at most 52 levels away). With the PyTorch
server a 1080p composition takes ~0.21 s at 0.5 and ~0.44 s at 1. In a Python with PyTorch the same is `EarthRenderer.render(camera, utc,
scale=0.5)` and `composite_hdr`, with `Camera.from_usd(world_from_camera, K, width, height,
world_to_ecef)`.

What the starting configuration sustains, and under which conditions: [Choosing a
preset](#choosing-a-preset). The steps where a new map of the Earth's light arrives take longer
(MuJoCo refits its lights to it in a thread and uses them four steps after the request, §4).

MuJoCo's part of a step is ~6 ms at `--supersample 2` (the render 1.2 ms, its reduction 4.2 ms):
the rest is the Earth's server. Blender's with `iterate` is ~23 ms (the draw and read-back 16,
the crop 6). Isaac's capture at 2 subframes is 33-36 ms: the step is bound by the GPU's work as
a whole, shared with the Earth.

**Afterwards**, in an environment with orbital-earth and PyTorch:

    python examples/compose.py --run runs/my-sat --globe <globe> --tiles <tiles> --video 30

For every frame it places the engine's camera in ECEF with the frame's transform, renders the
Earth at the frame's UTC in the units of `k_rgb`, composes the object over it (its `gain`
undone) and applies the camera look. The exposure is planned over the whole sequence
(`look.plan_exposure`): no flicker, no lag. It writes `composed/<frame>.png`,
`composed/<frame>-earth.png` (the Earth alone) and, with `--video FPS`, `composed/video.mp4`.

## 6. Pitfalls

- **Units.** Engines assume metres; a CAD export in millimetres makes a 10-km satellite. Use
  `--asset-scale` or scale on import.
- **Velocity.** The stage's X axis follows the target's *inertial* velocity. An Earth-relative
  velocity turns it by a few degrees.
- **Premultiplied alpha.** Blender's EXR and many engines premultiply colour by alpha. The run
  contract wants straight colour: divide by alpha where it is above zero.
- **Tone curves.** Composing in display space (sRGB, AgX, Filmic) breaks the shared exposure.
  Compose linear and let orbital-earth apply the look once.
- **Time.** The step's `utc` drives the Sun, the eclipse, the Earth's light and the Earth
  itself: send the instant your simulation is at.
- **Clipping planes.** Space scenes span 10 cm to kilometres; set near and far planes to match
  (Blender `clip_start` and `clip_end`, MuJoCo `visual.map.znear`/`zfar`).
- **Reflections of the Earth.** Only the environment map puts the Earth into the engine's
  reflections. The composed Earth is a background image, so it does not appear in the object's
  mirrors without the map.
