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
- getting your assets in;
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
| time per step, 720p / 1080p, the Earth composed in the loop (RTX 5080, see §5) | 0.30 / 0.42 s (32 samples, denoised on the GPU) | 0.013 / 0.023 s (2 × 2 supersampled; colour, depth, segmentation) | 0.35 / 0.54 s (16 RTX subframes) |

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
PyTorch) and follows it to 0.013 at worst over 800 random penumbra cases from 180 km to
40 000 km (`tests/test_eclipse.py`). `run.json` records it per frame (`sunlight_rgb`).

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
at 1280 x 720) is written and each step's EXR is deleted once composed (`run.json` still lists
the frames). Keep the Principled BSDF: metallic foil (MLI) reflects the Earth through the world
shader. The example writes 32-bit scene-linear EXR (RLE, lossless; view transform Standard); do
not bake AgX or Filmic into the frames.

In the loop (`--compose`) the Earth is asked for when the step arrives, so the server renders it
while Cycles renders the target; only the box the target's alpha covers is sent, premultiplied as
Cycles renders it (the `.npy`, straight, is made and written in a thread), and the server writes
the composed PNG behind its answer (`--compose-png`: before it). `--earth-quality realtime` asks
the server for its approximate Earth (hidden behind Blender's render: the step does not change).
A new map of the Earth's light is copied into the world's image after the step's answer;
Cycles' next render takes ~0.13 s more at 1080p, as after any change of the world (measured with
the pixels changed in place, a new file, the strength alone, the world's sampling map at 128 or
none and without the light tree: it is inside Cycles). `--timing` adds each stage's time (ms) to
the answers.

Faster settings, each approximate (compared by eye with Cycles at 32 samples over a sunlit, a
low-Sun and an eclipse frame; 1080p, the step's median over 22 steps with the Earth composed,
all measured in one session on an RTX 5080; the PSNR in the target's box of the composed 8-bit
images; two runs of the same setting differ by 69–78 dB):

| | step | step, `--drop-raw` | render | satellite's PSNR against 32 samples |
|---|---|---|---|---|
| Cycles, 128 samples (default) | 0.29 s | | 0.26 s | 40–51 dB |
| Cycles, 32 samples | 0.20 s | 0.18 s | 0.16 s | |
| Cycles, 32, `--denoiser optix` | 0.16 s | 0.14 s | 0.12 s | 50–51 dB |
| Cycles, 16 / 8 / 4 samples | 0.17 / 0.17 / 0.17 s | | 0.14 / 0.13 / 0.13 s | 36–51 / 33–49 / 30–46 dB |
| Cycles, 16 / 8, `--denoiser optix` | 0.14 / 0.12 s | | 0.10 / 0.08 s | 36–49 / 32–48 dB |
| `--render-box`, 32 samples | 0.09 s | 0.07 s | 0.05 s | 50–53 dB |
| `--render-box`, 32, `--denoiser optix` | 0.08 s | 0.06 s | 0.05 s | 49–51 dB |
| `--engine eevee`, 16 (default) / 8 samples | 0.10 / 0.09 s | 0.09 s | 0.06 / 0.05 s | 31–49 / 29–48 dB |

The step with the `.npy` waits for its writing (33 MB at 1080p, ~12 ms; 80–120 ms measured when
other processes wrote to the same disk): `--drop-raw` for speed.

The table is with the global product alone behind the target. With the tiled product (`--tiles`,
the Earth at full resolution) the server's Earth is heavier: it shares the GPU with Cycles and
loads the blocks that come into view over a sequence's first ~10 steps, so the step is longer
(measured back to back: Cycles 32 with OptiX 0.15 → 0.18 s, its render 0.12 → 0.13 s;
`--render-box` with OptiX 0.08 → 0.12 s, its render 0.05 → 0.06 s; waits of 40–100 ms for the
Earth on some of the first steps, none in the median).

- **Samples.** The denoiser cleans what the samples leave: fewer samples, smoother thin edges
  and textures (solar cells' grids). Below 32 the render shortens little (the scene's sync, the
  denoiser, the EXR stay: ~0.08 s with OptiX's).
- **`--denoiser optix`** (NVIDIA's, on an OptiX GPU; OpenImageDenoise on the CPU): ~45 ms less
  than OpenImageDenoise at 1080p; against 128 samples as close as OpenImageDenoise at 32
  (40–52 dB), slightly different in the details.
- **`--render-box`** renders only the box the target's bounds project to (a margin of 8 pixels):
  the same samples, the alpha identical, but the denoiser sees the box alone, ~4 % mean colour
  difference on the target at 8 samples. The time follows the target's size in the frame.
- **`--engine eevee`** (Blender's rasteriser): shadows from shadow maps, not traced rays; the
  Earth's light (the world) casts no shadows and the metal reflects it from a probe of the world
  (and the target's own parts in screen space); no multiple bounces. Largest differences when the
  Earth's light dominates (eclipse, low Sun). 16 samples by default: 64 look the same; most of its
  render does not depend on them (8: 8 ms less).
- Measured and left as they are: Cycles' persistent data (on: ~0.9 s a step without it), bounce
  limits and an adaptive threshold of 0.02 (the same images and time), the albedo and normal
  passes for the denoiser (~0.05 s less without them, the details softer: 46–51 dB), OpenImageIO's
  read-back of the EXR (slower than Blender's), EEVEE's probe at 256, its shadows and its tracing
  at half resolution (no faster) and EEVEE without ray tracing (~0.03 s less, the Earth's
  reflections lost in eclipse).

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
  approximate, faster Earth (`exact` by default). See §5 for the times.
- **The lights of a new map** are fitted in a thread as the map arrives; the step after the
  map's request waits for that fit (30–100 ms measured at 1080p). `--environment-no-wait` keeps
  the lights before until the fit is done and switches at the first step that finds it done
  (usually one step later), so that no step waits for it; the next map's step still does. Over
  66 steps of a night pass (realtime Earth) the composed images differ from the default only on
  the 1–4 steps after each map, by at most 5 levels of 255 on at most ~600 pixels of the target.

### Isaac Sim

    C:\isaacsim\python.bat examples\isaac_render_target.py --output runs\my-sat ^
        --target-usd my_satellite.usd --globe ~/earth/globe --server-python ~/venv/bin/python

The asset is referenced under the target prim, posed every step, in metres (set
`metersPerUnit` on your stage, or scale the reference). Use `UsdPreviewSurface` or MDL
materials. Isaac's Kit takes over Python's standard streams: the example reads the steps and
writes its answers on the process's own, so `--steps -` works as with the others.

**Two presets.** `--preset iterate` is for iterating: 4 subframes of 4 samples, the server's
realtime Earth and, with `--compose`, `--drop-raw`. `--preset production` is for the images
you keep: 16 subframes of 1 sample, the exact Earth and the raw frames on disk. Options given
explicitly win over the preset. At 1080p with the Earth composed (`--compose-scale 1`, the
tiled product behind; median of two runs each), against 64 subframes with DLAA (the satellite's
box, three states of light):

| | step | fps | PSNR vs 64 subframes (high sun / low sun / eclipse) |
|---|---|---|---|
| `--preset iterate` | 0.091 s | 11.0 | 36.4 / 33.9 / 34.9 dB |
| `--preset production` | 0.152 s | 6.6 | 40.6 / 34.8 / 35.7 dB |

The PSNR is scored on runs of the same settings with the raw frames on disk (the eclipse's
satellite needs the HDR frame). RTX is stochastic: two runs of 64 subframes differ as well, so
these compare settings rather than measure an error. `--subframes 2` with the iterate preset
gives 0.068 s a step (14.7 fps) and 35.5 / 32.6 / 34.9 dB.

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
the capture takes 44–49 ms at 4 subframes and 100–111 ms at 16. The app's own viewport is not rendered (it was a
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

## 5. Composing

**In the loop** (`--compose`): after every frame the engine sends it to the server through
the pipe (half floats, no files: 16 MB at 1080p in ~0.013 s), which renders the Earth for the
engine's camera at the step's instant, composes the object over it in linear light and applies
the camera look on the GPU, with an automatic exposure that follows the sequence (a white
lagging by ~0.3 s, as a camera's; from the second frame on it follows the metering of the frame
before, made aside while the frame is finished: under a GPU shared with the engine its waits
cost the step nothing, 47 → 40 ms median at 1080p under a synthetic full load, and through a dusk
at 10 steps a second the white differs by at most 0.03 EV), and sends back the PNG, written as
`<output>/composed/<name>.png` and named in the answer. **The Earth's rays at half the
resolution are the recommended default** (`--compose-scale 0.5`: 4 × fewer rays, resampled to
the camera's size; against all of them, 2.2 levels of 255 on average at 1080p, in the finest
cloud detail); `--compose-scale 1` renders them all. A 1080p composition takes ~0.21 s at 0.5
and ~0.44 s at 1. In a Python with PyTorch the same is `EarthRenderer.render(camera, utc,
scale=0.5)` and `composite_hdr`, with `Camera.from_usd(world_from_camera, K, width, height,
world_to_ecef)`.

Time per step through `EngineSession` (the simulation's side: sending the step, the engine's
render, the Earth composed, the answer), the examples' trajectory at 10 steps a second, a map
a second, RTX 5080 (median; the steps where a new map arrives take 0.1–0.4 s more):

| | 720p | 720p, Earth composed | 1080p | 1080p, Earth composed |
|---|---|---|---|---|
| Blender (Cycles, 32 samples) | 0.17 s | 0.30 s | 0.37 s | 0.42 s |
| MuJoCo (warp server) | 0.010 s | 0.013 s | 0.020 s | 0.023 s |
| Isaac Sim (16 subframes) | 0.24 s | 0.35 s | 0.29 s | 0.54 s |

Blender denoises with OpenImageDenoise on the GPU and keeps its scene between frames
(persistent data): on the CPU the denoiser alone took ~3 s a frame.

MuJoCo's row is with `orbital-earth serve` on the warp backend (exact; what it takes by
default where Warp and a CUDA GPU are there), the global product alone behind, the Earth's rays
all traced (`--compose-scale 1`) and MuJoCo 4.0.1 rendering 2 x 2 pixels a pixel
(`--supersample 2`), over 63 steps of the closed loop (`examples/closed_loop.py` replaying the
same 66 steps each run, steps that receive a new map included), the frame's `.npy` written. Its
lights are refitted to each new map in a worker thread: the step after a map waits for the fit
(~0.035 s with the Earth composed; 0.07–0.19 s at 1080p without it, the map's own rendering
included), and the step that sends a map's request waits for the map before its Earth
(0.03–0.14 s at 1080p). The 90th percentiles at 1080p: 0.027 s alone, 0.036 s with the Earth
composed.

The example reads back and reduces only the box the target's geoms can cover (their bounding
boxes projected through the camera, 2 pixels around; the whole frame when a geom is behind the
camera or the box's edge is reached), and with `--drop-raw` answers each step without waiting
for its files. Both give the same images: the frame and depth equal to the bit to the whole
frame's (tests/test_mujoco_render.py, 320 x 180 and 1920 x 1080, 1 to 3 x 3 sub-pixels), and the
composed PNGs equal pixel for pixel to the earlier version's over the 66 steps. At 1080p with the
Earth composed, the tiled product behind (`--tiles`, the clouds' detail; medians of two runs
each, the 90th percentile's range in brackets):

| | `--supersample 2` | `--supersample 1` |
|---|---|---|
| before the warp backend (PyTorch server, the global product, the example's earlier version) | 0.85 s (p90 0.88 s) | 0.34 s (p90 0.35 s) |
| warp server, the whole frame read back | 0.057 s (0.070–0.076 s) | 0.037 s (0.054–0.058 s) |
| the box alone read back (now) | 0.029 s (0.075–0.10 s) | 0.029 s (0.058–0.062 s) |
| now, `--drop-raw` | 0.028 s (0.048–0.081 s) | 0.028 s (0.048 s) |
| now, `--drop-raw --earth-quality realtime` | 0.024 s (0.063–0.11 s) | 0.022 s (0.045–0.074 s) |

With the box alone MuJoCo's part of the step is ~6 ms at `--supersample 2` (the render 1.2 ms,
its reduction 4.2 ms) and ~4 ms at 1; the rest is the Earth: the server's 14–17 ms (8–10 ms
realtime) and its composition, look and PNG, waited for 20–23 ms after the frame is sent (15–17
ms realtime). With the global product alone the same steps take 0.021 s (0.017 s realtime).
`--earth-quality realtime` changes the Earth (and the earthshine lights fitted to its maps:
the frame by up to 1/255).

Isaac's row is from an earlier version (Replicator's capture, two updates each, the app's
viewport rendered). Now, at 1080p with the Earth composed at `--compose-scale 1` and the tiled
product behind (`--tiles`; medians, the RTX capture in brackets):

| | before (Replicator, viewport) | now (`--capture direct`) |
|---|---|---|
| 16 subframes, `.npy` written | 0.196 s (0.157 s) | 0.152 s (0.112 s) |
| 16 subframes, `--drop-raw` | 0.150 s (0.138 s) | 0.140 s (0.108 s) |
| 4 subframes, `.npy` written | 0.107 s (0.065 s) | 0.091 s (0.048 s) |
| 4 subframes, `--drop-raw` (now `--preset iterate`) | 0.090 s (0.068 s) | 0.091 s (0.044 s) |

At 4 subframes the step waits for the server as long as for RTX: after the frame, 21–33 ms
for what is left of the Earth on the shared GPU and the composition, the exposure's metering
(7–11 ms), the look and the PNG. The Earth at half its rays (`--compose-scale 0.5`) gave
0.087 s. The example asks for the Earth as the step arrives, so it renders during the
capture. Asking for it before the capture instead, so that the two do not share the GPU, or
after the frame, left the 4-subframe step within the runs' noise (0.087–0.106 s against
0.091–0.101 s; ±10 ms between equal runs). It lengthened the 16-subframe step by ~30 ms, where
the Earth no longer hides behind the long capture.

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
