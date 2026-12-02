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
| time per step, 720p / 1080p, the Earth composed in the loop (RTX 5080, see §5) | 1080p: 0.025–0.030 s (`--preset iterate`, EEVEE and the realtime Earth), 0.34 s (`production`, Cycles at 128 samples) | 0.013 / 0.023 s (2 × 2 supersampled; colour, depth, segmentation) | 1080p: 0.044 s (`--preset iterate`, 2 RTX subframes), 0.10 s (`production`, 16) |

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
at 1280 x 720) is written (nor, with `--eevee-render`, each step's EXR kept; `run.json` still
lists the frames). Keep the Principled BSDF: metallic foil (MLI) reflects the Earth through the
world shader. The frames are scene-linear floats (view transform Standard; where a render is read
through a file, a 32-bit EXR, RLE, lossless); do not bake AgX or Filmic into the frames.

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

`--preset` sets the render as a whole (each setting still overridden by its own option):
`production` is the defaults (Cycles, 128 samples, OptiX's denoiser on an OptiX GPU, the exact
Earth), `iterate` the server's realtime Earth (`--earth-quality realtime`) and
EEVEE drawn off screen, 4 samples, the target's box alone. Measured at 1920 x 1080 over the
tiled Earth (`--tiles`), `--drop-raw`, on an RTX 5080: the step from the Earth's request to the
composed answer, median and 90th percentile over 22 steps of one sequence; the satellite's PSNR
in its box of the composed 8-bit images, in sunlight (69° above the horizon), low Sun (14°) and
eclipse (600 s into the umbra); all in one session (two runs of Cycles at 32 samples differ by
63–78 dB).

| | step (median · p90) | fps | render | PSNR against Cycles 32 (sun · low Sun · eclipse) |
|---|---|---|---|---|
| `--preset production` (then: Cycles, 128 samples, OpenImageDenoise) | 342 · 435 ms | 2.9 | 310 ms | 43 · 39 · 56 dB |
| Cycles, 32 samples | 231 · 287 ms | 4.3 | 210 ms | |
| Cycles, 32, `--denoiser optix` | 180 · 205 ms | 5.6 | 153 ms | 53 · 48 · 55 dB |
| `--render-box`, 32, `--denoiser optix` | 87 · 137 ms | 11.5 | 64 ms | 52 · 48 · 55 dB |
| `--render-box --render-scale 0.5`, 16, `--denoiser optix` | 77 · 101 ms | 12.9 | 38 ms | 30 · 28 · 52 dB |
| `--preset iterate` (then: `--engine eevee --samples 8 --render-box`) | 69 · 145 ms | 14.4 | 34 ms | 34 · 26 · 43 dB |
| `--engine eevee --samples 4 --render-box` | 80 · 116 ms | 12.5 | 16 ms | 31 · 25 · 43 dB |
| `--engine eevee` (16 samples, the whole frame) | 78 · 131 ms | 12.8 | 45 ms | 34 · 26 · 43 dB |

Before the read-back in memory, the importance map at 256 x 128, the "Noisy Image" pass left out
and EEVEE drawn off screen (the same session, interleaved): Cycles 32 289 · 328 ms, with OptiX
255 · 296, its box 112 · 179, EEVEE 197 · 273, production 424 · 511. With `iterate`, and with
any setting under ~80 ms, the step is the Earth's server's, not Blender's: Blender renders in
16–40 ms; the rest is the answer (the server's stages ~17 ms, the tiled Earth's host work
15–25 ms, and ~20 ms between those and the client's wait not yet explained). The step with the
`.npy` waits for its writing (33 MB at 1080p, ~12 ms; 80–120 ms measured when other processes
wrote to the same disk): `--drop-raw` for speed. The tiled Earth loads the blocks that come
into view over a sequence's first ~10 steps: waits of 40–100 ms for it on some of them (the p90).

Since, Jason-3 along 90 steps in sunlight (the same settings; before and after interleaved, two
pairs in one session): `iterate` 57.8 · 66.2 → 35.0 · 70.6 ms a step (~28 fps; the other pair
56.1 · 65.3 → 35.5 · 72.7). From the asset's meshes joined into one (below: the scene's update
after the target moves 9.4 → 0.4 ms), 4 samples instead of 8 (~4 ms), and the off-screen buffer
grown by 64 pixels instead of 256 with only the box read back, made half floats in the pass that
crops it (the render and read-back 29 → 16 ms). The satellite 43 dB from before's in sunlight;
its PSNR against `production` (Cycles 128) 29.5 dB in sunlight, 36.7 in eclipse (29.8 before:
EEVEE's eclipse, below). `production`, OptiX's denoiser now its default: 274 · 282 ms (3.7 fps;
328 with `--keep-objects`), 52 dB against OpenImageDenoise's. With `iterate` Blender's part is
~23 ms (the draw and read-back 16, the crop 6), the compose's answer ~9 (the Earth's GPU work
~19 ms, alongside); the 90th percentile is the Earth's server's: runs of ~15 steps with its host
work at 25–40 ms.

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
  `--eevee-render` uses Blender's render instead (through an EXR). 16 samples by default: 64
  look the same; 8 and 4 (iterate) change little. EEVEE keeps its light probes and buffers in
  half floats, which lose radiances under ~6e-5: in eclipse the target's only light, the
  Earth's night side (~1e-7), was lost (the target black, with a red speck from EEVEE's ray
  tracing). Its lights (the sun lamp and the world) are scaled by a power of two that brings the
  brighter to ~1 and the pixels divided back: the eclipse like Cycles' (36.7 dB against Cycles
  128, 29.8 before), the image in sunlight the same.
- **The asset's meshes joined.** Its plain meshes (no modifiers, shape keys, constraints,
  animation or children) are joined into one object on import (`--keep-objects`: as they come):
  Blender's update of the scene after the target moves follows the number of objects (Jason-3's
  247: 9.4 ms with EEVEE, 0.4 joined; `production` 328 → 274 ms a step), the image the same (47
  dB against the parts with EEVEE, its samples' noise).
- Measured and left as they are: Cycles' persistent data (on: ~0.9 s a step without it), bounce
  limits and an adaptive threshold of 0.02 (the same images and time; adaptive sampling off:
  1 ms), the albedo and normal passes for the denoiser (~0.05 s less without them, the details
  softer: 46–51 dB), EEVEE's probe at 256, its shadows and its tracing at half resolution (no
  faster) and EEVEE without ray tracing (~0.03 s less, the Earth's reflections lost in eclipse).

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

**Two presets.** `--preset iterate` is for iterating: 2 subframes of 4 samples, the server's
realtime Earth and, with `--compose`, `--drop-raw`. `--preset production` is for the images
you keep: 16 subframes of 1 sample, the exact Earth and the raw frames on disk. Options given
explicitly win over the preset. At 1080p with the Earth composed (`--compose-scale 1`, the
tiled product behind), on a 30 fps sequence (90 steps around a satellite turning 10°/s, 15 m
away, `--drop-raw`: the step's median and 90th percentile), against 64 subframes with DLAA (the
satellite's box, three states of light):

| | step | fps | PSNR vs 64 subframes (high sun / low sun / eclipse) |
|---|---|---|---|
| `--preset iterate` | 0.043–0.045 s (p90 0.049–0.051 s) | 23 | 32.0 / 32.3 / 34.5 dB |
| `--preset production` | 0.100 s (p90 0.110 s) | 10 | 40.3 / 34.8 / 35.4 dB |
| `--preset iterate --compose-scale 0.5` | 0.034 s (p90 0.037 s) | 30 | 34.4 / 32.3 / 34.7 dB |
| the same, `--subframes 1 --spp 8` | 0.031 s (p90 0.035 s) | 33 | 33.8 / 31.9 / 33.2 dB |

The PSNR is scored on runs of the same settings with the raw frames on disk (the eclipse's
satellite needs the HDR frame), on the examples' 5 fps trajectory; there the step varies more
between runs (iterate 0.036–0.067 s, production 0.140 s: the server's work depends on how far
the view moved). RTX is stochastic: two runs of 64 subframes differ as well (49 dB), and 2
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
| 4 subframes, `--drop-raw` | 0.090 s (0.068 s) | 0.091 s (0.044 s) |

With that server, at 4 subframes the step waited for the server as long as for RTX: after the
frame, 21–33 ms for what was left of the Earth on the shared GPU and the composition, the
exposure's metering
(7–11 ms), the look and the PNG. The Earth at half its rays (`--compose-scale 0.5`) gave
0.087 s. The example asks for the Earth as the step arrives, so it renders during the
capture. Asking for it before the capture instead, so that the two do not share the GPU, or
after the frame, left the 4-subframe step within the runs' noise (0.087–0.106 s against
0.091–0.101 s; ±10 ms between equal runs). It lengthened the 16-subframe step by ~30 ms, where
the Earth no longer hides behind the long capture.

The server since (the Earth asked for ahead without the rays the target hid) composes a 30 fps
sequence 7–9 ms after the frame. On the 90 steps above, `--drop-raw`: 16 subframes
0.100–0.116 s, 4 subframes 0.052 s, 2 (`--preset iterate`) 0.043–0.048 s, of which the capture
is 33–36 ms. At 2 subframes the Earth asked for before the capture gave 0.046 s, with it 0.047
s and after the frame 0.059 s (the Earth's 21 ms then in series): it is still asked for as the
step arrives.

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
