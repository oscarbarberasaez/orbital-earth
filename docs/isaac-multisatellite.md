# Several vehicles in Isaac Sim

[`examples/isaac_render_target.py`](../examples/isaac_render_target.py) draws the steps'
`objects` (the format is in the docstring of `orbital_worlds/steps.py`) besides the target. All
the vehicles are in **one** RTX scene: the renderer decides which hides which and casts their
shadows on one another, and each step gives **one** RGBA, composed **once** over the Earth. A
step without objects renders exactly as before, with the same options, presets, capture,
calibration and light. The vehicles' code is in
[`examples/isaac_vehicles.py`](../examples/isaac_vehicles.py).

```
python -m orbital_worlds.steps --crossing 3 --seconds 2 --fps 10 > crossing.jsonl
C:\isaacsim\python.bat examples\isaac_render_target.py --output runs\isaac-crossing ^
    --steps crossing.jsonl
```

## Models

The first step declares every vehicle of the run (`ObjectRoster`); a later step may leave one
out or mark it `"active": false`, but not bring a new id nor change an id's `asset`.

| `asset` | what is drawn | shared by |
|---|---|---|
| `null` | the target's model: `--target-usd`, else the built-in satellite | every `null` |
| `"builtin"` | the built-in satellite (bus, two panels, antenna, its own materials) | every copy |
| a USD file (`.usd`, `.usda`, `.usdc`, `.usdz`; a relative path is read from the working folder) | the file's default prim (and what is under it), with its own root transform | every copy of that file, however its path is written |
| a URI (`omniverse://...`, `https://...`, any `scheme://`) | the same, opened by USD's asset resolver under Kit | every copy naming the same URI |

Each vehicle is a prim under `/World/Objects` that the steps pose (one `xformOp:transform` and
its visibility, nothing else) with an **instanceable** child `Model` that references its
model's prototype under the abstract `/Prototypes` (never drawn): the copies of one model are
USD instances of one prototype, so RTX gets one geometry per model. A file's prototype holds a
child `Root` that references the file's default prim **without a type of its own**, so the
default prim keeps its type (`Xform`, `Scope`, or a geometric root such as a `Mesh` or `Cube`)
and its own transform ops: a part's world transform is `pose x root x part`. `--target-usd`'s
`/World/Target/Asset` is now untyped too (before, it was defined as an `Xform`, which replaced
a geometric root's type).

## What is refused, and when

The cases below stop the run with an error instead of drawing something else than what was
asked. They are the cases checked, not every way a file can render differently from its own
stage (see the materials below).

- Before Isaac Sim starts (the first step is read first): a local `asset` that is not
  `"builtin"` nor a USD file (an `.obj`, an MJCF), a missing file, a folder, an empty file;
  the same for `--target-usd`; a step that is not valid (orbital_worlds.steps); no steps at
  all. A URI is not opened then (no network before Kit): as `--target-usd` took it before the
  objects, it is kept as written, not made a local path, and checked in the next stage. A
  Windows drive (`C:/`, `C:\`) is a local path, not a URI.
- Once Kit has started, before any file is referenced (`check_usd`, pxr): a file or URI USD
  cannot open (a URI through the resolver Kit has loaded); no `defaultPrim`, or one that names no prim, an `over`, a `class` or an inactive prim;
  a prim under it whose `xformOpOrder` starts with `!resetXformStack!` (it would not follow
  the pose); a transform that is not finite, or a default prim whose own transform is
  singular; no render geometry (no visible gprim or point instancer of purpose `default` or
  `render` with non-empty bounds).
- While the steps run: a new id or a changed asset (`ObjectRoster.poses`).

**What a reference leaves out.** A vehicle (and `--target-usd`) references the file's default
prim, so only that prim and what is under it come into the scene. A relationship of the model
that targets a prim outside it, typically a material bound from a sibling `/Looks`, cannot be
mapped into the scene: USD drops it with a warning on the console, not an error, and
`check_usd` does not refuse the file. Those parts then render without that material (with the
renderer's default). Keep the model's materials under its default prim; checked with pxr in
`tests/test_isaac_usd.py` (a binding to a sibling `/Looks` dropped, one under the default prim
kept), not rendered.

An uncaught error is answered on the standard output as
`ORBITAL_WORLDS_REPLY {"error": "<type>: <message>", "name": <the step, when one was being
rendered>}`, which `orbital_worlds.client.EngineSession.render` raises; the run's files
(run.json with the frames written before), the Earth's light loop and its server and Kit are
closed, and the process ends with code 1. Wrong arguments still end with argparse's code 2.

## Poses, activation and capture

At every step each vehicle is posed at its stage pose or hidden (`visibility = invisible`
where it is inactive or left out: not drawn and casting no shadow), all in one
`Sdf.ChangeBlock`, the visibility authored only where it changes. The vehicles are created
hidden: the radiometric calibration, the earthshine checks and the frame-latency tests at the
start (`--capture direct`'s latency, `--capture replicator`'s stale-frame test) see the target
alone, as in a single-vehicle run.

The check of every frame with one update (the alpha box against the projected move) uses the
box of the **whole formation**: the bounds of the target's shapes and of every active
vehicle's, each at its pose, a vehicle wholly behind the camera or outside the frame adding
nothing. The alpha box covers every vehicle drawn, so the target's box alone would miss lags
(a still target, a moving deputy) and find lags that are not. With no objects the box and the
test are those of before. The composition still gets the alpha box, now the formation's.

## Records

- `run.json` (only when the steps have objects): `objects` (`id`, `asset`, `model`) and
  `prototypes` (`{model: [ids]}`); per frame `objects` (`id`, `active`, the stage `pose` when
  active) and `formation_radius_m` (the farthest active vehicle from the target).
- The reply of each step: `objects`, the ids drawn besides the target.

No depth or label images are written: their frame synchrony with the colour has not been
verified for this capture path.

## How it is checked

- [`tests/test_isaac_vehicles.py`](../tests/test_isaac_vehicles.py), NumPy alone (CI): models,
  shared prototypes and refusals; the records with a vehicle declared inactive, appearing,
  disappearing and left out; the formation's box (a vehicle beside the target, out of the
  frame, behind the camera, across its plane) and, without companions, the same box and lag
  test as before on random cases; on a crossing, the formation's test finds every stale frame
  and no current one lagging, where the target's alone misses stale frames (and, on a
  synthetic case, finds a lag that is not); the error answer (closers in reverse order, Kit
  closed with code 1); the example run by this Python on wrong first steps, answered before
  Isaac Sim is needed, and through `EngineSession`; the vehicles posed only in the steps'
  loop, after the calibrations and latency tests.
- [`tests/test_isaac_usd.py`](../tests/test_isaac_usd.py), pxr on the CPU (Isaac Sim's
  Python without Kit, or any Python with pxr; skipped otherwise): the scene on an in-memory
  stage with built-in copies, one file by a relative and an absolute path, a `Cube` root with
  an `xformOp:transform`, a file with nested instances, and a `Mesh` root as `--target-usd`:
  one prototype per model, posed prims not instances and carrying only their op and
  visibility, the roots' types kept, every part at `pose x root x part` (1e-9; metres away from
  a root composed above the pose or dropped), hidden at the start and exactly where inactive,
  the shapes' corners; the files `check_usd` accepts and the 16 it refuses; a URI no resolver
  opens refused as unreadable (an unknown scheme: no network); a material outside the default
  prim dropped by the reference.
- `tests/test_isaac_vehicles.py` also: `omniverse://`, `https://`, `http://` and `file://`
  URIs kept as written and not read before Kit (opening a file is forbidden in that test), one
  prototype per URI; Windows drives and relative paths still checked as local files; the
  example run with `--target-usd` set to a URI (and an object naming it) gets past the checks
  before Kit up to importing Isaac Sim.

Not checked here: rendering with RTX (instances, visibility and shadows as drawn, the
formation's lag test on real frames), the error hook under a running Kit, and opening a real
`omniverse://` or `https://` URI through Kit's resolver. Those need Isaac
Sim on the GPU (`tests/test_isaac_render.py` renders the single target).

## Limits

- The light is the target's (the Sun's direction, the Earth's shadow, the earthshine dome):
  right for a close formation; `formation_radius_m` is recorded to judge it.
- The Earth never hides a vehicle: the composition puts the whole RGBA in front of it.
- The scene is fixed by the first step.
- A file's units and up axis are not converted: the default prim comes as authored in them;
  what is outside it does not come (see the materials above).
- The projected bounds enclose more than the silhouettes: a vehicle whose bounds reach into
  the frame while it does not can cost a frame one extra update (never a wrong frame).
