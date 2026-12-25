# Several vehicles in one scene (MuJoCo)

A close formation, a rendezvous with a third spacecraft, vehicles crossing in front of the
servicer's camera: every vehicle is rendered by MuJoCo in **one scene**, so the engine decides
which hides which and casts their shadows on one another, and each camera gets **one** RGBA,
composed **once** over the Earth. More vehicles add foreground work (geometry, shadows), not
Earth work. A step without objects renders exactly as before.

## The steps

A step may carry `"objects"`, each `{"id", "frame", "position", "quaternion_wxyz"?, "asset"?,
"active"?}` with `frame` one of `"stage"`, `"target"`, `"eci"`, `"ecef"` (the format and its
checks: [`orbital_worlds/steps.py`](../orbital_worlds/steps.py), `Step.from_dict`,
`SceneObject`, `object_dict`). `ObjectRoster(first_step)` fixes the run's vehicles:

- the **first step declares every object** of the run (one that comes later is declared there
  with `"active": false`); a later step may list them in any order or leave one out (inactive
  there), but may not bring a new id nor change an id's `asset` (a `ValueError`);
- `roster.labels` = `{"target": 1, <first object>: 2, ...}`, in the first step's order: read
  them from the run, never assume them.

## MuJoCo

[`examples/mujoco_render_target.py`](../examples/mujoco_render_target.py) makes one mocap body
per object when it prepares the scene and poses it at every step.

- **Models** (`asset`): `null` the target's (`--asset`, or the built-in satellite);
  `"builtin"` the built-in satellite (its materials shared by its copies); a `.obj`/`.stl` file
  (loaded once for every vehicle naming it; `--asset-scale` applies); an `.xml` MJCF (its
  bodies attached, copied per vehicle). An object's MJCF with tendons, flexes or skins, or with
  geoms, sites or lights directly in its worldbody, is refused, naming them (the same for the
  target's MJCF copied by `null`). Paths are read from the working folder.
- **Names**: each object is the body `object:<label>`, its elements under `object:<label>/`;
  the target's names are unchanged (`asset/`, the built-in's geoms, the mesh geom `asset`). No
  ids can clash (`"a"` with an MJCF body `"b"` beside `"a/b"`); `run.json` and the replies keep
  the ids as given.
- **Hidden vehicles**: an inactive or left-out object's geoms and sites go to a group no view
  draws (not seen, no shadow, no label) and its own lights are switched off; when it comes back
  they are restored as they were.
- **The scene's extent** (the far plane, the Sun's shadow map) spans the objects active at the
  first step; those inactive then are added after it is measured, so one declared far away to
  come later changes nothing in what is seen now.
- **The near plane** (MuJoCo's is 0.002 x the extent) is, in metres, the target alone's: the
  scene without its objects is measured first, and when the objects stretch the extent the
  model's `vis.map.znear` is scaled back so the near plane stays where it was. A vehicle active
  far away at the first step (25 km would make it 50 m) does not clip the target or the
  calibration's panel; every render, `FastRender`'s depth and `--render-check`'s reference read
  the same planes from the model. A step without objects renders exactly as before.
- **Calibration** (`k_rgb`, `--check-earthshine`): the panel alone, lit by the Sun (and the
  Earth's lights) alone: every object hidden, no vehicle's site, tendon, skin or flex drawn,
  the models' own lights off.
- **The frame**: the single render (`FastRender`) reads back the box every drawn vehicle can
  cover (the whole frame when the scene draws a site or anything else than a geom);
  `--render-check` compares it to the three-render reference, `--drop-raw` sends that box.

Options (the defaults are unchanged):

| option | effect |
|---|---|
| `--crossing N` | instead of the examples' trajectory, N vehicles crossing in front of a still camera (`orbital_worlds.steps.crossing_steps` at `--utc`, `--lat`, `--lon`, over `--seconds` at `--fps`); not with `--steps`; N >= 1 |
| `--ids` | also `<name>-ids.npy` (h x w, uint16): the label of the vehicle seen in each pixel, one more render (the segmentation); not with `--drop-raw` |

What a step adds beyond the single-target run:

- `<name>-ids.npy` (`--ids`): of a pixel's s x s subpixels, the label of the **nearest**
  covered one (the one the depth is); 0 wherever the alpha is 0, and also where that nearest
  subpixel is a tendon, skin or flex of the target's MJCF (drawn and covering, neither a geom
  nor a site);
- `run.json`: at the run level `objects` (`id`, `asset`, `label`) and `labels` (with objects
  or `--ids`); per frame `objects` (`id`, `active`, the stage `pose` when active) and
  `formation_radius_m` (the farthest active object from the target);
- the reply: `ids` (with `--ids`), `objects` (the active ids, with objects); with `--timing`,
  `ids` (ms) in its `timing`.

```
python -m orbital_worlds.steps --crossing 3 --seconds 4 --fps 10 > crossing.jsonl
python examples/mujoco_render_target.py --output runs/crossing --steps crossing.jsonl --ids
python examples/mujoco_render_target.py --output runs/crossing --crossing 3 --ids \
    --globe ~/earth/globe-2026-09-22 --server-python ~/venv/bin/python --compose
```

How it is checked: [`tests/test_mujoco_objects.py`](../tests/test_mujoco_objects.py), the
example run end to end with MuJoCo (set `ORBITAL_WORLDS_MUJOCO_PYTHON` to a Python that has it;
`MUJOCO_GL=egl` or `osmesa` without a display).

## Limits

- **The light is the target's**: the Sun's direction, the Earth's shadow and the earthshine
  are evaluated at the target and used for every vehicle, right for a close formation;
  `formation_radius_m` is recorded per frame to judge it.
- **The Earth never hides a vehicle**: the composition puts the whole RGBA in front of it.
- **The near plane**: ~2.0 m with the built-in satellite (0.002 x the extent of the scene
  without objects, which counts the calibration's panel 1 km below the target; with another
  `--asset`, 0.002 x its scene's extent). Whatever is nearer the camera than that is clipped,
  the target as when alone and every other vehicle too.
- **The far plane and the shadow map span the scene's extent**: an object active at the first
  step far away widens both. The far plane is 50 x the extent (~1 250 km with one vehicle
  25 km away): one appearing later beyond it is clipped. The Sun's shadow map is spread over
  the extent, so its texels cover more metres and the shadows may coarsen (in the 25 km check,
  the target's colours did not change; that is one case, not a bound).
- **Depth precision** with the near plane held while the far plane grows: measured, not
  derived for every case (`tests/test_mujoco_objects.py`; 192 x 108, 2 x 2 subsamples). A
  2 km cube 25 km away decodes within 3e-7 of its ray-traced depth with a software rasteriser
  (llvmpipe). On a GPU (an RTX 5080; other GPUs and drivers not measured) it is off by up to
  3e-5 on the faces seen at ~8 deg, within 3.5e-7 on the one seen at 74 deg: the vertices are
  snapped to 1/256 of a render pixel (a model that reproduces its buffer to 2e-7, found by
  measuring, not from a specification), which shifts the depth by up to (|dz/du| + |dz/dv|) / 512,
  the depth's slopes in m per render pixel; the test checks that bound plus 1e-6 of the depth.
  The target is within the test's 1e-5 of its depth when alone.
- **The scene is fixed by the first step**: no vehicle can join later undeclared, no id can
  change model.
- **At most 8 lights are drawn**, the world's first (the Sun, then with `--globe` its 7 lights
  of the Earth): with `--globe` no vehicle's own light is drawn.
- Labels are uint16 (65 534 objects, checked by the roster). This guide covers MuJoCo alone;
  an engine that does not read `objects` renders the target alone.
