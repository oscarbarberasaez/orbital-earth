"""The other vehicles of examples/isaac_render_target.py (the steps' "objects",
orbital_worlds.steps): their models, their USD prims, their poses and visibility, the box the
whole formation covers in the image, the run's records of them, and an uncaught error answered
to the simulation. The first part needs NumPy alone; the USD part imports pxr when called (Isaac
Sim's Python, no renderer needed). docs/isaac-multisatellite.md tells how they are used."""

import contextlib
import os
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from orbital_worlds.steps import reply

BUILTIN = "builtin"  # an object's "asset" for the example's built-in satellite
USD_SUFFIXES = (".usd", ".usda", ".usdc", ".usdz")
OBJECTS_PATH = "/World/Objects"
MODEL = "Model"  # a vehicle's instanceable child, under the prim the steps pose
PROTOTYPES_PATH = "/Prototypes"  # an abstract (class) root: never drawn, only referenced
BUILTIN_PROTOTYPE = f"{PROTOTYPES_PATH}/Builtin"
FILE_ROOT = "Root"  # under a file's prototype: the prim that references the file's default prim
DOME_TYPES = ("DomeLight", "DomeLight_1")  # UsdLux's lights of the whole scene
MAX_SHAPES = 4096  # the shapes' boxes kept per model for the projected box (as the target's)
# a URI (omniverse://, https://, any scheme://): USD's asset resolver opens it, not the file
# system (a scheme of 2 characters or more: a Windows drive, C:/ or C:\, stays a path)
URI = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+://")


# --- without USD (NumPy alone) ----------------------------------------------------------------

def prim_name(oid, index):
    """A valid USD prim name for the object `oid`, the `index`-th of the roster (unique: the
    index keeps apart ids that differ only in characters USD names cannot hold)."""
    return f"v{index + 1:04d}_" + re.sub(r"[^A-Za-z0-9_]", "_", oid)


def model_key(asset, target_usd=None, cwd=None):
    """What a vehicle is drawn with: BUILTIN, a URI as written, or a USD file's absolute path
    (POSIX separators: one key per file however it is written). `asset` None is the target's
    model (`target_usd`, else the built-in one); a relative path is read from `cwd` (default:
    the working folder). A URI (omniverse://, https://; `URI`) is not made a local path nor
    read here (no network before Kit starts): as --target-usd took it before, it is kept as
    written, for USD's resolver; check_usd opens it once Kit has started. A local asset is
    checked here, before Kit starts: ValueError when it is not a USD file (an MJCF, a mesh),
    missing, a folder, empty or unreadable. What is inside is checked by check_usd."""
    if asset is None:
        asset = target_usd or BUILTIN
    if asset == BUILTIN:
        return BUILTIN
    if URI.match(asset):
        return asset
    path = Path(asset)
    if not path.is_absolute():
        path = Path(cwd or os.getcwd()) / path
    if path.suffix.lower() not in USD_SUFFIXES:
        raise ValueError(f"asset {asset!r}: Isaac Sim draws {BUILTIN!r} or a USD file "
                         f"({', '.join(USD_SUFFIXES)}), not this one: convert it to USD")
    if not path.is_file():
        raise ValueError(f"asset {asset!r}: no such file ({path})")
    try:
        with open(path, "rb") as f:
            empty = not f.read(1)
    except OSError as error:
        raise ValueError(f"asset {asset!r}: unreadable ({error})") from error
    if empty:
        raise ValueError(f"asset {asset!r}: an empty file ({path})")
    return path.resolve().as_posix()


def object_plan(roster, target_usd=None, cwd=None):
    """The roster's vehicles (orbital_worlds.steps.ObjectRoster) as the scene makes them, in its
    order: each one's `id`, the prim the steps pose (`path`), its `model` (model_key) and the
    `prototype` its copies share (one per model)."""
    plan, prototypes = [], {}
    for k, oid in enumerate(roster.ids):
        model = model_key(roster.assets[oid], target_usd, cwd)
        if model not in prototypes:
            files = sum(m != BUILTIN for m in prototypes)
            prototypes[model] = (BUILTIN_PROTOTYPE if model == BUILTIN else
                                 f"{PROTOTYPES_PATH}/File{files + 1:04d}")  # fmt: skip
        plan.append({"id": oid, "path": f"{OBJECTS_PATH}/{prim_name(oid, k)}", "model": model,
                     "prototype": prototypes[model]})  # fmt: skip
    return plan


def prototypes(plan):
    """{model: [ids]}: the vehicles that share each model's prototype."""
    out = {}
    for entry in plan:
        out.setdefault(entry["model"], []).append(entry["id"])
    return out


def run_objects(roster, plan):
    """run.json's entries for the vehicles: {} without objects (a single vehicle's run.json is
    what it was)."""
    if not len(roster):
        return {}
    return {"objects": [{"id": e["id"], "asset": roster.assets[e["id"]], "model": e["model"]}
                        for e in plan],
            "prototypes": prototypes(plan)}  # fmt: skip


def frame_objects(ids, poses):
    """A frame's entries for the vehicles: each one's `id`, `active` and stage `pose` (when
    active), and `formation_radius_m` (the farthest active one from the target, whose light
    they all get); {} without objects."""
    if not ids:
        return {}
    return {"objects": [{"id": oid, "active": pose is not None,
                         **({"pose": np.asarray(pose).tolist()} if pose is not None else {})}
                        for oid, pose in zip(ids, poses, strict=True)],
            "formation_radius_m": float(max([np.linalg.norm(p[:3, 3]) for p in poses
                                             if p is not None], default=0.0))}  # fmt: skip


def active_ids(ids, poses):
    return [oid for oid, pose in zip(ids, poses, strict=True) if pose is not None]


def formation_box(K, width, height, world_from_camera, shapes):
    """The box (x0, y0, x1, y1; pixels, clipped to the frame) of the bounds of every vehicle in
    view, projected by the pinhole K for a camera (OpenGL: it looks along its -Z). `shapes`:
    (pose 4 x 4, corners N x 4 homogeneous in that pose's frame) for each vehicle drawn. A
    vehicle wholly behind the camera, or wholly outside the frame, adds nothing (its clipped box
    would stretch the formation's to an edge where nothing is drawn). None when the box cannot
    be told: a vehicle across the camera's plane, or none in view. With one vehicle in front of
    the camera and in the frame it is that vehicle's clipped box."""
    camera_from_world = np.linalg.inv(world_from_camera)
    lo, hi = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
    for pose, corners in shapes:
        p = (camera_from_world @ np.asarray(pose, float) @ np.asarray(corners, float).T)[:3]
        behind = p[2] > -1e-3
        if behind.all():
            continue
        if behind.any():
            return None
        u = K[0, 2] + K[0, 0] * p[0] / -p[2]
        v = K[1, 2] - K[1, 1] * p[1] / -p[2]
        if u.max() <= 0 or v.max() <= 0 or u.min() >= width or v.min() >= height:
            continue
        lo = np.minimum(lo, [u.min(), v.min()])
        hi = np.maximum(hi, [u.max(), v.max()])
    if not np.isfinite(lo).all():
        return None
    return np.clip([lo[0], lo[1], hi[0], hi[1]], 0, [width, height, width, height])


def frame_lags(box, last_box, own, prev, still_px=4):
    """Whether a frame's alpha box (`box`) is still the last frame's (`last_box`): `own` and
    `prev` are the formation's projected boxes (formation_box) for this step and the last. It
    lagged when it stayed nearer the last frame's box than where the projected move puts it.
    False when that cannot be told: no last frame, an empty alpha box, a projected box unknown
    or a projected move within `still_px` pixels."""
    if last_box is None or tuple(box) == (0, 0, 0, 0) or tuple(last_box) == (0, 0, 0, 0):
        return False
    if own is None or prev is None or np.abs(own - prev).max() <= still_px:
        return False
    stayed = np.abs(np.subtract(box, last_box)).max()
    moved = np.abs(np.subtract(box, np.add(last_box, own - prev))).max()
    return bool(stayed < moved)


class ErrorAnswer:
    """An uncaught error answered as orbital_worlds.client.EngineSession raises it: installed as
    sys.excepthook, it prints the traceback, answers `ORBITAL_WORLDS_REPLY {"error": "<type>:
    <message>", "name": <the step being rendered, if any>}` on `replies`, calls `closers` in
    reverse order (each one even if another fails: the run's files, the Earth's server), closes
    `app` (Kit, once started) and ends the process with code 1 (Kit's own shutdown would end it
    with 0)."""

    def __init__(self, replies):
        self.replies, self.app, self.name, self.closers = replies, None, None, []

    def install(self):
        sys.excepthook = self
        return self

    def __call__(self, kind, value, tb):
        traceback.print_exception(kind, value, tb)
        fields = {"error": f"{kind.__name__}: {value}"}
        if self.name:
            fields["name"] = self.name
        with contextlib.suppress(Exception):
            reply(stream=self.replies, **fields)
        for close in reversed(self.closers):
            try:
                close()
            except Exception:  # noqa: BLE001 (the error is answered already)
                traceback.print_exc()
        end_process(self.app, 1)


def end_process(app, code):
    """Kit closed, if started, and the process ended with `code`."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    if app is not None:
        try:
            app.close(exit_code=code)
        except TypeError:  # a SimulationApp without exit_code: end now with the code
            os._exit(code)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    os._exit(code)


# --- in USD (pxr, imported when called) --------------------------------------------------------

def gf_matrix(m):
    """A column-convention 4 x 4 as a Gf.Matrix4d (USD stores rows)."""
    from pxr import Gf

    return Gf.Matrix4d(*np.asarray(m, float).T.ravel().tolist())


def material(stage, path, colour, roughness=0.6, metallic=0.0):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def box(stage, path, size, translate, mat):
    from pxr import Gf, UsdGeom, UsdShade

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*translate))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
    return cube


def satellite_materials(stage, looks):
    """The built-in satellite's materials under `looks`: gold foil, solar cells, white."""
    return (material(stage, f"{looks}/Gold", (0.72, 0.55, 0.25), roughness=0.4, metallic=0.6),
            material(stage, f"{looks}/Panel", (0.03, 0.05, 0.12), roughness=0.3),
            material(stage, f"{looks}/White", (0.8, 0.8, 0.8), roughness=0.7))  # fmt: skip


def satellite(stage, root, gold, panel, white):
    """The built-in satellite under `root`: a box bus, two solar panels, an antenna."""
    box(stage, f"{root}/Bus", (1.2, 1.2, 1.6), (0, 0, 0), gold)
    box(stage, f"{root}/PanelLeft", (3.0, 0.04, 1.0), (-2.2, 0, 0), panel)
    box(stage, f"{root}/PanelRight", (3.0, 0.04, 1.0), (2.2, 0, 0), panel)
    box(stage, f"{root}/Antenna", (0.5, 0.5, 0.1), (0, 0, 0.9), white)


def _drawn(prim):
    """A gprim or point instancer a renderer draws: its purpose default or render, visible."""
    from pxr import UsdGeom

    if not (prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.PointInstancer)):
        return False
    image = UsdGeom.Imageable(prim)
    return (image.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)
            and image.ComputeVisibility() != UsdGeom.Tokens.invisible)  # fmt: skip


def check_usd(path):
    """A USD file (or a URI, opened through USD's asset resolver: under Kit, the one Isaac
    Sim loads for omniverse:// and http(s)://) checked with pxr before it is referenced, for
    what would stop it from being drawn as a vehicle: it opens; its default prim is named,
    defined (not an `over`), concrete (not a `class`) and active; no prim under it (instance
    proxies included) resets the transform stack (it would ignore the pose the steps give:
    `!resetXformStack!`); every transform under it is finite,
    the root's own invertible; and it holds render geometry: a gprim or point instancer of
    purpose default or render, visible, with non-empty bounds. Its root's own transform ops
    (an up-axis correction, an offset) are kept: they compose below the vehicle's pose.
    Returns {"default_prim", "type"} (the root's type, kept as it is); else ValueError. Not
    everything is caught: a reference brings the default prim alone, and USD drops (a warning)
    the relationships that target prims outside it, such as a material bound from a sibling
    /Looks: those parts render without it (docs/isaac-multisatellite.md)."""
    from pxr import Tf, Usd, UsdGeom

    try:
        stage = Usd.Stage.Open(str(path), Usd.Stage.LoadAll)
    except Tf.ErrorException as error:
        raise ValueError(f"USD file {path}: unreadable ({str(error).strip()})") from error
    if stage is None:
        raise ValueError(f"USD file {path}: unreadable")
    named = stage.GetRootLayer().defaultPrim
    if not named:
        raise ValueError(f"USD file {path}: no default prim (defaultPrim): a reference to it "
                         "would bring nothing")
    root = stage.GetDefaultPrim()
    if not root or not root.IsDefined() or root.IsAbstract() or not root.IsActive():
        raise ValueError(f"USD file {path}: its default prim {named!r} is not a defined, "
                         "concrete, active prim of it")
    time = Usd.TimeCode.Default()
    cache = UsdGeom.BBoxCache(time, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    drawn = False
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        xf = UsdGeom.Xformable(prim)
        if not xf:
            continue
        if xf.GetResetXformStack():
            raise ValueError(f"USD file {path}: {prim.GetPath()} resets the transform stack "
                             "(!resetXformStack!): it would not follow the vehicle's pose")
        try:
            local = np.array(xf.GetLocalTransformation(time), float)
        except Tf.ErrorException as error:
            raise ValueError(f"USD file {path}: {prim.GetPath()}'s transform cannot be "
                             f"computed ({str(error).strip()})") from error
        if not np.isfinite(local).all():
            raise ValueError(f"USD file {path}: {prim.GetPath()}'s transform is not finite")
        if prim == root and abs(np.linalg.det(local[:3, :3])) < 1e-12:
            raise ValueError(f"USD file {path}: its default prim's own transform is singular")
        if not drawn and _drawn(prim):
            drawn = not cache.ComputeUntransformedBound(prim).ComputeAlignedRange().IsEmpty()
    if not drawn:
        raise ValueError(f"USD file {path}: no render geometry under its default prim "
                         f"{named!r} (no visible gprim of purpose default or render with "
                         "bounds): nothing would be drawn")
    return {"default_prim": str(root.GetPath()), "type": str(root.GetTypeName())}


def drop_domes(prim):
    """Deactivate the dome lights a referenced model brings under `prim` and return their
    paths. A dome lights the whole scene, and RTX draws only one: a model's own (Blender's USD
    export writes its world as one, `env_light`) would take the place of the Earth's light. An
    instance that holds one is made a plain copy first (nothing under an instance can be
    edited). Other lights are the model's own lamps and stay. For prototypes, before they are
    instanced."""
    from pxr import Usd

    every = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
    dropped = []
    while True:
        dome = next((p for p in Usd.PrimRange(prim, every) if p.IsActive()
                     and str(p.GetTypeName()) in DOME_TYPES), None)  # fmt: skip
        if dome is None:
            return dropped
        above = [p for p in dome.GetPath().GetPrefixes() if p.HasPrefix(prim.GetPath())]
        shared = next((q for p in above if (q := prim.GetStage().GetPrimAtPath(p))
                       .IsInstanceable()), None)  # the outermost: what is under it is a proxy
        if shared is not None:
            shared.SetInstanceable(False)
            continue
        dome.SetActive(False)
        dropped.append(str(dome.GetPath()))


def shape_corners(prim, limit=MAX_SHAPES):
    """The corners (N x 4, homogeneous) of the boxes of the shapes under `prim` (each shape's
    own box, instance proxies included), in `prim`'s frame: what the projected box of a frame
    is made of. The whole bound when no shape has one. Computed on visible prims (a bounds
    cache leaves the invisible out)."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_,
                                                        UsdGeom.Tokens.render])  # fmt: skip
    ranges = [cache.ComputeRelativeBound(p, prim).ComputeAlignedRange()
              for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate))
              if p.IsA(UsdGeom.Gprim)]  # fmt: skip
    ranges = [r for r in ranges if not r.IsEmpty()][:limit] or [
        cache.ComputeUntransformedBound(prim).ComputeAlignedRange()]
    return np.array([[x, y, z, 1.0] for r in ranges for x in (r.GetMin()[0], r.GetMax()[0])
                     for y in (r.GetMin()[1], r.GetMax()[1])
                     for z in (r.GetMin()[2], r.GetMax()[2])])  # fmt: skip


@dataclass
class Vehicle:
    """An object in the scene: the prim the steps pose (`prim`: its own transform op and its
    visibility, nothing else authored on it), its instanceable child (`model`: only the
    internal reference to its prototype), the `corners` of its shapes in the posed prim's frame
    (shape_corners) and whether it is shown (`visible`)."""

    id: str
    prim: object
    model: object
    transform: object
    visibility: object
    corners: np.ndarray
    visible: bool = True


def build_prototypes(stage, plan, builtin=None):
    """The prototypes of `plan`'s models under the abstract /Prototypes (never drawn): the
    built-in satellite (`builtin(stage, root)` builds it under `root`, its materials inside it)
    and, per USD file, an Xform whose child Root references the file's default prim. Root is
    defined without a type of its own: the default prim's type (Xform, Scope, or a Mesh or Cube
    root) and its own transform ops are the file's, its dome lights left out (drop_domes)."""
    from pxr import UsdGeom

    made = {}
    for entry in plan:
        if entry["prototype"] in made:
            continue
        if not made:
            stage.CreateClassPrim(PROTOTYPES_PATH)
        path = entry["prototype"]
        UsdGeom.Xform.Define(stage, path)
        if entry["model"] == BUILTIN:
            if builtin is None:
                raise ValueError("the built-in satellite is needed but no builder was given")
            builtin(stage, path)
        else:
            root = stage.DefinePrim(f"{path}/{FILE_ROOT}")
            root.GetReferences().AddReference(entry["model"])
            drop_domes(root)
        made[path] = entry["model"]
    return made


def build_vehicles(stage, plan, first_poses, builtin=None):
    """Every object of `plan` (object_plan) as a prim under /World/Objects that the steps pose
    (one transform op of its own, at its first-step pose: `first_poses`, None for identity, and
    its visibility) with, under it, an instanceable child (Model) that internally references
    its model's prototype (build_prototypes): the copies of one model are instances of one USD
    prototype, a part's world transform pose x the model's root x the part. Every vehicle ends
    hidden (the calibrations and the frame-latency tests run without them); its corners are
    measured before (a bounds cache leaves invisible prims out)."""
    from pxr import UsdGeom

    if not plan:
        return []
    build_prototypes(stage, plan, builtin)
    UsdGeom.Xform.Define(stage, OBJECTS_PATH)
    vehicles, corners = [], {}
    for entry, pose in zip(plan, first_poses, strict=True):
        xf = UsdGeom.Xform.Define(stage, entry["path"])
        model = stage.DefinePrim(f"{entry['path']}/{MODEL}")
        model.GetReferences().AddInternalReference(entry["prototype"])
        model.SetInstanceable(True)
        op = xf.AddTransformOp()
        op.Set(gf_matrix(np.eye(4) if pose is None else pose))
        visibility = xf.CreateVisibilityAttr()
        visibility.Set(UsdGeom.Tokens.inherited)
        if entry["prototype"] not in corners:  # the copies of one model: the same shapes
            corners[entry["prototype"]] = shape_corners(xf.GetPrim())
        vehicles.append(Vehicle(entry["id"], xf.GetPrim(), model, op, visibility,
                                corners[entry["prototype"]]))  # fmt: skip
    hide_vehicles(vehicles)
    return vehicles


def pose_vehicles(vehicles, poses):
    """Each vehicle at its pose (4 x 4, in the stage), or hidden (None: inactive or left out;
    invisible, so neither drawn nor casting a shadow); visibility authored only where it
    changes, all in one change block."""
    from pxr import Sdf, UsdGeom

    with Sdf.ChangeBlock():
        for v, pose in zip(vehicles, poses, strict=True):
            if pose is not None:
                v.transform.Set(gf_matrix(pose))
            if (pose is not None) != v.visible:
                v.visible = pose is not None
                v.visibility.Set(UsdGeom.Tokens.inherited if v.visible
                                 else UsdGeom.Tokens.invisible)  # fmt: skip


def hide_vehicles(vehicles):
    pose_vehicles(vehicles, [None] * len(vehicles))
