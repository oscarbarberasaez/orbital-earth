# Several vehicles in Blender

`examples/blender_render_target.py` renders the steps' `"objects"` (the format is in
`orbital_worlds/steps.py`) in the same scene as the target, so the renderer itself decides
which vehicle hides which and casts their shadows on one another. Each step still gives one
frame and, with `--compose`, one composition with the Earth. A step without `"objects"` (or
with an empty list) renders exactly as a single-vehicle run, and its `run.json` has none of the
fields below.

```json
{"utc": "...", "frame": "eci", "target": {...}, "camera": {...},
 "objects": [{"id": "deputy-1", "frame": "target", "position": [0, -12, 2],
              "quaternion_wxyz": [1, 0, 0, 0], "asset": "deputy.glb"},
             {"id": "deputy-2", "frame": "stage", "position": [30, 4, 0], "active": false}]}
```

`python -m orbital_worlds.steps --crossing 3 > crossing.jsonl` writes a ready-made crossing.

## The scene

- The steps' first step declares every vehicle of the run (`ObjectRoster`). A later step can
  leave a vehicle out (it is then inactive) but cannot bring a new id or change an asset.
- `"asset"`: `null` draws the target's model (`--asset`, or the built-in satellite), `"builtin"`
  draws the built-in satellite, anything else is a model file in a format `--asset` takes,
  relative to the working folder. `--asset-scale` and `--asset-rotation` apply to every file.
- A model is built once. Every other vehicle that draws it gets a copy that shares its meshes
  and materials (a linked duplicate). Each copy keeps its parenting, its parent inverses, and
  turns its modifiers', constraints' and drivers' references to its own objects (geometry-nodes
  object inputs and Hooks included, the Hook's inverse kept). Geometry-nodes inputs are read
  and set as Blender 5.0 keeps them (ID properties of the modifier) and as 5.3 does
  (`modifier.properties.inputs`); a Blender with neither stops the run with a message. The
  built-in satellite's wings face the Sun for each copy's attitude at the first step.
- An inactive vehicle is out of the render: not seen, no shadow, in no reflection. With EEVEE
  drawn off screen (`--preset iterate`) it is hidden the same way.
- `--render-box` renders the box that the target and every active vehicle cover together,
  where they are at that step (a vehicle shown again after being inactive included).
- Light: the Sun, the Earth's shadow and the Earth's light are computed at the target and apply
  to every vehicle. This holds for a close formation; each step records how far the vehicles
  are from the target (`formation_radius_m`) so you can judge it.

## What is refused

The run stops with a message and exit code 1, before the step it cannot render. Nothing is
silently left out.

| Case | When |
|---|---|
| a model file that does not exist | before anything is written |
| a copy whose model keeps references to its own objects in shared data (a material's or a node group's object, a collection, a particle system's instanced object, a driver on a mesh) | before anything is written: give that vehicle its own model file or remove the reference |
| a copy that does not draw its model as the model draws itself (an object moved or deformed differently once the vehicles are placed apart) | before anything is written |
| a vehicle the first step did not declare, or an asset that changes | before that step |
| an active vehicle whose geometry reaches beyond the camera's far clip (10 km) | before that step |
| `--resume` where the vehicles (ids, assets) or the content of a model file differ from the recorded run | before anything is written; `run.json` is left as it was |

The copy check places the model's vehicle at the origin and each copy 45 m away and turned
57°, then compares every object of each copy, in its vehicle's axes, with its original
(world matrix with constraints and drivers evaluated, and the evaluated vertices of objects
with modifiers) to 0.1 mm.

## What is written

- `run.json`: `"objects"` (`[{"id", "asset"}]`), `"scene"` (vehicles, objects, meshes and
  materials: copies add objects, not meshes or materials) and, in `"provenance"`,
  `"objects_sha256"` (the model each vehicle draws; `null` for the built-in). Every frame has
  `"objects"` (`[{"id", "active", "pose"}]`, the pose 4 x 4 in the stage, absent when
  inactive) and `"formation_radius_m"`.
- Each step's answer has `"objects"`: the ids of the active vehicles.

## Tests

`tests/test_blender_objects.py` (needs Blender, renders on the CPU with Cycles and draws with
EEVEE) checks the single-vehicle compatibility bit for bit, the visibility and shadows, the
crossings and the render box (a vehicle shown again far from where it was hidden), the copies
of a hierarchical `.blend` with a Hook, geometry nodes, a Mirror and a constraint, and each
refusal above. Its Blender runs use `--python-exit-code 2`: without it a Python error in the
script ends Blender with exit code 0.
