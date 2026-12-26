# Several cameras at once

A scene seen by several cameras in each step (an exterior view and the ones on the wrists of a
servicer's arms, a stereo pair, several sensors) costs far less than each camera drawn on its own,
if it is asked for in the right way: the cameras share the Earth they see, and the server works
while the engine draws. This page is that way: the loop to copy, its rules and what each is worth,
how to tell that it works, and what is shared underneath.
[`examples/several_cameras.py`](../examples/several_cameras.py) is the loop, runnable without an
engine; it times it against the other ways of asking for the same images:

    python examples/several_cameras.py --globe <globe> --tiles <tiles> \
        --server-python <python> --output runs/several

## The loop

One server for all the cameras, with `production`'s settings (results and videos to keep):

```python
server = EarthServer.start(globe, python, tiles=tiles, quality="realtime", reuse="world",
                           reanchor="whole", tiled_px=7168, vram=13)
```

and every step in this order:

```python
# 1. every camera's Earth, as soon as the step's state is known and before the engine draws
asked = {v.name: server.earth(v.pose, v.K, v.width, v.height, stage, utc, scale=1.0,
                              supersample=2, sequence=v.name) for v in views}
# 2. each frame sent as soon as the engine has it, its image not waited for
sent = {}
for v in views:
    rgba = my_engine.render(v)
    sent[v.name] = server.compose_async(v.pose, v.K, v.width, v.height, stage, utc, rgba, k_rgb,
                                        scale=1.0, supersample=2, sequence=v.name, dt=dt,
                                        earth=asked[v.name], reply="raw")
# 3. the images, at the end of the step
images = {name: pending.result()["rgb"] for name, pending in sent.items()}
```

A closed loop collects the images in the step, as here. One that only writes them (a video) asks
for `reply="none"` with an `out`, collects each step's answers after sending the next one's
Earths, and calls `server.flush()` at the end.

`iterate` (developing, closed loops where the time matters more than the last detail) is the same
loop without `reuse` and `reanchor` and with `supersample=1`: its cameras share the patch and, where
one sees what another has drawn, its image.

In a Python with PyTorch, without a server, `renderer.for_camera(name)` is an `EarthRenderer` that
shares the scene's globe, clouds and patches with `renderer` and keeps the rest to itself; the same
one for the same name, `renderer.drop_camera(name)` to let go of it:

```python
renderer = EarthRenderer(globe, tiles=tiles, backend="warp", quality="realtime",
                         reuse="world", reanchor="whole")
for utc, cameras in steps:
    for name, camera in cameras.items():
        image = renderer.for_camera(name).render(camera, utc, supersample=2, as_tensor=True)
```

## The rules

1. **One server for the whole scene.** Two servers share nothing: two globes and two patches in the
   card's memory, and each draws all its ground.
2. **A `sequence` name for each camera, the same in every step.** The name is the camera's history.
   Two cameras under one name are a cut for each other in every frame: no reuse, and with
   the tiles the patch assembled again each time (seconds). Do not put the step's number, the clip
   or the time in the name. 8 names at most at once; one not asked for in 600 requests is let go.
3. **All the cameras in every step, never one whole view and then the next.** What a camera takes
   from another are its samples *of the same step*. If you drew a view at a time to spare the
   patch's assembly, that is no longer needed: cameras that look elsewhere hold a patch each.
4. **Ask for all the Earths first (`server.earth`), then draw.** The request returns at once. If
   each camera's frame is composed without it, the Earth starts when the engine has ended, and
   each camera pays the engine's time plus the server's. Pass `compose` the same pose, `K`, size,
   instant, `scale`, `supersample` and `supersample_where`: with any difference the server draws
   it again.
5. **Send each frame with `compose_async` and collect at the end.** `compose` waits for the image
   before the engine starts the next camera.
6. **First the camera that sees the most ground**, in the same order every step. The others take
   from it. The first camera pays for its ground; one whose view lies in the first one's has its
   image turned, with no rays of its own. Where the cameras are a little turned to each other and
   the application lets you, give the first a view 5-10 % wider: what falls out of its border is
   what the others still have to trace. Those that look the same way, the same `K` and size.
7. **The same `utc` for all the cameras of a step.** An instant of its own for each camera leaves
   nothing to share (a rolling trigger of milliseconds: give them the step's instant if the
   application can take it).
8. **Similar pixels on the ground, where you can choose.** Cameras within 5 km of each other share
   where their pixels on the ground are alike, within a factor of ~1.35. A wide view and a
   telephoto of the same place share the patch, not the rays. An image is turned for another camera
   if its pixels are no more than 1.1 times larger, nor 1.35 times smaller.
9. **Each camera at the size you use.** A wrist's camera that feeds a network at 640 x 360 is
   asked for at 640 x 360, not drawn larger and reduced.
10. **`dt` is the time since that camera's last frame** (0 at its first). Its automatic exposure
    follows it, apart from the other cameras'.
11. **The Earth's light once a step, not once a camera.** The map of `server.environment` (or
    `EarthLightLoop`) lights the scene; it does not depend on the camera.
12. **Cameras at different rates may share too**, when they coincide: one drawn every third step
    takes from the others in the steps it is drawn. One drawn more often than the rest keeps a
    history of its own.
13. **Steps under ~0.25 s apart.** The reuse is for a scene that moves on continuously. Over 0.5 s
    of the scene's time between frames each frame is a cut: keep `reuse="none"` there; the patch is
    still shared.

## Pictures and sensors in one scene

Each camera says what it is for. One that stands for a real camera takes `sensor`, and gets what
that camera would read (motion blur, noise, saturation, its own automatic exposure); the exterior
view, without it, stays the picture it was, to the bit:

```python
sensors = {"wrist0": "navcam", "wrist1": "navcam",
           "approach": {"profile": "navcam-rgb", "changes": {"f_number": 2.8}, "seed": 7}}
for v in views:                                             # "exterior" is not in it
    sent[v.name] = server.compose_async(..., sequence=v.name, sensor=sensors.get(v.name))
answer = sent["wrist0"].result()
answer["dn"], answer["sensor"]["exposure_s"]                # instead of "rgb" and "white"
```

`examples/several_cameras.py --wrist-sensor navcam` is that scene. The Earth is drawn and shared as
before. The profiles, the camera's turn and the rest of the options: [sensor.md](sensor.md).

## With each engine

- **Blender.** `bpy.ops.render.render` holds Blender's Python, not the server's: ask for the
  Earths before the first camera's render, and send each camera's frame before `scene.camera`
  changes for the next. Read the frame with a transparent film as linear RGBA, `premultiplied=True`.
- **MuJoCo.** One `Renderer` a size, `update_scene(data, camera=name)` for each camera; the Earths
  asked for after `mj_step` and before the first `render`.
- **Isaac Sim.** All the render products of a step come from the same update of the app: ask for
  the Earths before it, then send the frames one after another.
- **The same GPU for the engine and the server**: their work overlaps but shares the card, so a
  step is not shorter than the sum of their GPU work. What the overlap saves is the CPU's work,
  the transfers and the waits.

## Memory

At `tiled_px=7168` a patch is ~3 GB, two for a moment as it changes, and a camera that looks at
other ground holds one of its own if the card has room. The reuse's samples are ~570 MiB for a
camera of 1920 x 1080 with `whole`, in proportion to its pixels, and nothing for a camera drawn from
the others'. If the engine needs the card: first `tiled_px` 4096, then `reuse="none"`, then
`handover="single"`.

## Is it working?

- `answer["earth_reused"]` is true in every image: the Earth asked for ahead is the one used. False:
  some setting differs between `earth` and `compose` (rule 4; the server says so on its standard
  error).
- The second camera of the same ground costs a fraction of the first: compare a run with it and
  one without. If it costs the same: another instant (7), other pixels (8), or a name that changes
  (2).
- A step of seconds is a patch assembled in it: the first one, or any change with
  `handover="single"` (else the next patch is assembled meanwhile). In every step: two cameras
  under one name, or no room for a second patch (Memory).
- `profile=True` in `compose` gives the server's time by stages: `earth_wait` is how long the image
  waited for its Earth. Near zero, the engine is the brake; near `earth_gpu`, the server is.
- Leave the first ~40 steps out of a measurement: the kernels, the patches and the histories are
  made in them.

## What is shared

(`orbital_worlds/cameras.py`, `orbital_worlds/fast/turn.py`, `orbital_worlds/fast/reuse.py`)

- *The image*, where the background is nearly the same. Metres apart and hundreds of km up, what
  arrives along a direction is the same light at both cameras: the second one's Earth is the first
  one's, turned, with the step between them corrected for on the ground
  (`orbital_worlds/fast/turn.py`). What the first did not draw (its border, what its vehicle hides)
  has the second one's own rays; from the next step on the first draws what its vehicle hides too.
  - *Cameras that look the same way* (a stereo pair, sensors side by side): the image alone, with
    any settings. Nothing is lost: the pixels fall on the other's.
  - *Turned to each other, one ray a pixel* (`iterate`): the image alone, where it holds half of the
    view or more. Its error is that of the camera's own rays.
  - *Turned to each other, with the reuse*: a lookup between pixels would blur the finest detail, so
    the ground comes from the samples they share (below) and the limb, the halo and the space
    from the image.
  - *Turned to each other, more rays a pixel without the reuse*: its own rays, as alone.
  - It holds only between cameras of the same instant and settings, and as far apart as the clouds
    stay in place within 0.1 pixels: from 420 km up and at 1920 px, some hundreds of metres with a
    view 50° wide, ~100 m with one of 10° at the limb. Farther apart they share the samples.
  - `renderer.turns.on = False` turns it off, to compare.
- *The patch.* One box is assembled for the ground of all the cameras it can hold, and it moves
  on for all of them. A camera that looks elsewhere (the exterior one towards the limb, the wrist's
  straight down) holds a patch of its own, no wider than its ground, where the GPU's memory has room
  for it (1 GiB is left free for whoever shares the GPU); without the room, or with `handover`
  "single", the patch goes from one to the other, assembled again at each change, as it did in
  every step before.
- *The rays* (with the reuse). A camera first takes, from the samples the cameras before it drew for
  the same step, the ground it sees too, and traces its own only for the rest: its rays grow with
  the ground seen, not with the number of cameras. The first camera of a step is the same to the bit
  as alone, and so is one that shares no ground.
- *The history.* A camera whose ground the others see nearly whole (95 %) is their guest: it keeps
  no samples of its own and is drawn from theirs, with the image turned, or 2 x 2 rays a pixel,
  where they miss some. As it turns away from them its own history is built two classes a frame,
  with no slow frame; if they go at once (let go, or a view that jumps) it starts as after a cut.

A camera that looks elsewhere does not share its edge: the limb, the halo of space around it and
what a vehicle uncovers, whose rays are its own. The ground's radiance is that of the first camera's
point of view (a metre away from 400 km up).

## Measured

Through the server, a servicer's grasp at 1342 km in 60 steps 0.27 s apart: an exterior view 50° off
the vertical (2560 x 1440, 2 x 2 rays) and the two wrists' cameras, 1 m apart, that look straight
down (1280 x 720, 1 ray); the mean of the last 30 steps, the Earth alone, 2026-12-23, an RTX 5080,
one run of each. The first and the last with the CPU shared with other work, the second with it
quiet. Each camera waits for the one before:

| | ms a step |
|---|---|
| under one name | 8430 |
| a `sequence` each | 126 |
| the same with `reuse="world"`, `reanchor="whole"` | 64 |

And what not waiting gives: `examples/several_cameras.py` as it comes (one camera of
1920 x 1080 and two of 1280 x 720, 2 x 2 rays, that reuse, a stand-in engine that takes 10 ms a
frame) in 100 steps, the CPU quiet:

| | ms a step | without the engine's 30 |
|---|---|---|
| `in-turn`: each camera waits for the one before | 65.3 | 35.3 |
| `together`: the loop above | 44.9 | 14.9 |

Its cameras gain little from the image: the exterior one looks ahead and the wrists' straight down.
What the image and the samples shared give, by how the cameras look: the Earth alone, in Python,
cameras of 1920 x 1080 and 40° wide, 424 km up, 50° off the vertical and a metre from the first;
the median ms of a step on an RTX 5080 with the CPU quiet, 2026-12-25. In brackets, with
`renderer.turns.on = False`:

| | `production` (2 x 2 rays, that reuse) | `iterate` (1 ray) |
|---|---|---|
| one camera | 7.9 | 7.2 |
| four that look the same way | 8.1 (18.9) | 7.0 |
| four turned 1 - 3° to each other | 17.9 (32.6) | 12.4 (21.4) |
| four turned 20 - 60° | 31.0 (31.0) | 13.7 |

The error of the second camera's image against 6 x 6 rays, in levels of 255 of a display of it:
`production` 0.09 in every row, with the image or without it; `iterate` 0.22 turned 5°, where its own
rays have 0.25.
