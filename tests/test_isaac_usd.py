"""Several vehicles in examples/isaac_render_target.py, the scene in REAL USD: isaac_vehicles
builds it on an in-memory stage with pxr, in a Python that has it (ORBITAL_WORLDS_ISAAC: Isaac
Sim's python.bat or python.sh; else C:\\isaacsim\\python.bat when it exists; else this Python
if it imports pxr). No Kit, no renderer, no GPU: what is checked is what RTX is given
(prototypes shared, instances, poses composed with the models' own root transforms, the
roots' types, visibility, the shapes' corners) and which USD files are refused; not what RTX
draws (tests/test_isaac_render.py renders). Skipped without such a Python."""

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from orbital_worlds.steps import crossing_steps, matrix_to_quaternion

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path(r"C:\isaacsim\python.bat")
MARK = "ISAAC_USD_RESULT "


def usd_python():
    given = os.environ.get("ORBITAL_WORLDS_ISAAC")
    if given:
        return given
    if os.name == "nt" and DEFAULT.is_file():
        return str(DEFAULT)
    return sys.executable if importlib.util.find_spec("pxr") else None


PYTHON = usd_python()
pytestmark = pytest.mark.skipif(PYTHON is None, reason="needs pxr (Isaac Sim's Python: set "
                                "ORBITAL_WORLDS_ISAAC)")  # fmt: skip

DRIVER = r'''
import json, sys
import numpy as np
root, config_path = sys.argv[1:3]
sys.path[:0] = [root, root + "/examples"]
import isaac_vehicles as iv
from pxr import Usd, UsdGeom, UsdShade
from orbital_worlds.steps import ObjectRoster, Step

PROXIES = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
TIME = Usd.TimeCode.Default()

def world(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(TIME)).T

def gprims(prim):
    return [p for p in Usd.PrimRange(prim, PROXIES) if p.IsA(UsdGeom.Gprim)]

def scene(case):
    steps = [Step.from_dict(d, i) for i, d in enumerate(case["steps"])]
    roster = ObjectRoster(steps[0])
    plan = iv.object_plan(roster, case.get("target_usd"), case["cwd"])
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    # the target as the example makes it
    target_model = iv.model_key(None, case.get("target_usd"), case["cwd"])
    gold, panel, white = iv.satellite_materials(stage, "/World/Looks")
    target = UsdGeom.Xform.Define(stage, "/World/Target")
    if case.get("target_usd"):
        asset = stage.DefinePrim("/World/Target/Asset")
        asset.GetReferences().AddReference(target_model)
        iv.drop_domes(asset)
    else:
        iv.satellite(stage, "/World/Target", gold, panel, white)
    vehicles = iv.build_vehicles(
        stage, plan, [steps[0].object(o).pose for o in roster.ids],
        builtin=lambda st, r: iv.satellite(st, r, *iv.satellite_materials(st, f"{r}/Looks")))
    out = {"plan": plan, "target_corners": iv.shape_corners(target.GetPrim()).tolist()}
    out["target_asset_type"] = (str(stage.GetPrimAtPath("/World/Target/Asset").GetTypeName())
                                if case.get("target_usd") else None)
    out["initial"] = {v.id: sorted({str(UsdGeom.Imageable(p).ComputeVisibility())
                                    for p in [v.prim, *gprims(v.prim)]}) for v in vehicles}
    out["vehicles"] = {v.id: {
        "instance": v.model.IsInstance(), "posed_instance": v.prim.IsInstance(),
        "prototype": str(v.model.GetPrototype().GetPath()) if v.model.IsInstance() else None,
        "posed_ops": [str(o.GetOpName()) for o in UsdGeom.Xformable(v.prim).GetOrderedXformOps()],
        "posed_authored": sorted(a.GetName() for a in v.prim.GetAuthoredProperties()),
        "model_authored": sorted(a.GetName() for a in v.model.GetAuthoredProperties()),
        "model_type": str(v.model.GetTypeName()),
        "root_type": str(stage.GetPrimAtPath(f"{v.prim.GetPath()}/Model/Root").GetTypeName())
                     if stage.GetPrimAtPath(f"{v.prim.GetPath()}/Model/Root") else None,
        "corners": v.corners.tolist(),
        "materials": sorted({str(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
                                 .GetPath()) for p in gprims(v.prim)}),
    } for v in vehicles}
    out["prototypes_traversed"] = [str(p.GetPath()) for p in stage.Traverse()
                                   if str(p.GetPath()).startswith(iv.PROTOTYPES_PATH)]
    out["prototypes_class"] = stage.GetPrimAtPath(iv.PROTOTYPES_PATH).IsAbstract()
    out["lights"] = sorted(str(p.GetPath()) for p in Usd.PrimRange(stage.GetPseudoRoot(), PROXIES)
                           if "Light" in str(p.GetTypeName()))
    out["drawn"] = sorted(str(p.GetPath()) for p in gprims(stage.GetPseudoRoot()))
    out["steps"] = []
    for step in steps:
        poses = roster.poses(step)
        xf = UsdGeom.Xformable(target.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(iv.gf_matrix(step.target_pose))
        iv.pose_vehicles(vehicles, poses)
        entry = {"_target": {str(p.GetPath()): world(p).tolist()
                             for p in gprims(target.GetPrim())}}
        for v, pose in zip(vehicles, poses):
            entry[v.id] = {
                "visibility": sorted({str(UsdGeom.Imageable(p).ComputeVisibility())
                                      for p in [v.prim, *gprims(v.prim)]}),
                "world": world(v.prim).tolist(),
                "parts": {str(p.GetPath()): world(p).tolist() for p in gprims(v.prim)}}
        out["steps"].append(entry)
    return out

def file_parts(path):
    """Each drawn part of a file, its path under the default prim and its transform in the
    file's own stage (root x part: the default prim at the top)."""
    stage = Usd.Stage.Open(path)
    root = stage.GetDefaultPrim()
    return {str(p.GetPath())[len(str(root.GetPath())):]: world(p).tolist()
            for p in gprims(root)}

def check(path):
    try:
        return {"ok": iv.check_usd(path)}
    except ValueError as error:
        return {"error": str(error)}

config = json.load(open(config_path, encoding="utf-8"))
result = {"scenes": [scene(c) for c in config["scenes"]],
          "files": {p: file_parts(p) for p in config["parts_of"]},
          "checks": {p: check(p) for p in config["check"]},
          "modules": sorted(m for m in ("omni", "carb", "isaacsim") if m in sys.modules)}
print("ISAAC_USD_RESULT " + json.dumps(result))
'''

# models with root transforms of their own (an Xform root with translate and rotateXYZ, a Cube
# root with an xformOp:transform: a geometric root type), a Mesh root (the target), a Scope
# root, a model with nested instances of its own
GOOD = {
    "xform_root.usda": '''#usda 1.0
(
    defaultPrim = "Sat"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Sat"
{
    double3 xformOp:translate = (1, 2, 3)
    float3 xformOp:rotateXYZ = (90, 0, 30)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    def Cube "Body"
    {
        double size = 2
        double3 xformOp:translate = (0.5, 0, 0)
        float3 xformOp:scale = (1, 0.5, 0.25)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }
    def Sphere "Dish"
    {
        double radius = 0.3
        double3 xformOp:translate = (0, 0, 1)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
''',
    "cube_root.usda": '''#usda 1.0
(
    defaultPrim = "Box"
)
def Cube "Box"
{
    double size = 1.5
    matrix4d xformOp:transform = ( (0, 1, 0, 0), (-1, 0, 0, 0), (0, 0, 1, 0), (0.25, -2, 0.5, 1) )
    uniform token[] xformOpOrder = ["xformOp:transform"]
}
''',
    "mesh_root.usda": '''#usda 1.0
(
    defaultPrim = "Panel"
)
def Mesh "Panel"
{
    point3f[] points = [(-1, -0.5, 0), (1, -0.5, 0), (1, 0.5, 0), (-1, 0.5, 0)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    float3[] extent = [(-1, -0.5, 0), (1, 0.5, 0)]
    double3 xformOp:translate = (0, 0, 0.75)
    float3 xformOp:rotateXYZ = (0, 30, 0)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
}
''',
    "scope_root.usda": '''#usda 1.0
(
    defaultPrim = "Kit"
)
def Scope "Kit"
{
    def Cube "Part"
    {
        double size = 0.5
    }
}
''',
    "nested.usda": '''#usda 1.0
(
    defaultPrim = "Truss"
)
class Xform "Beam"
{
    def Cube "Bar"
    {
        double size = 0.2
    }
}
def Xform "Truss"
{
    def Xform "A" (
        instanceable = true
        references = </Beam>
    )
    {
        double3 xformOp:translate = (1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "B" (
        instanceable = true
        references = </Beam>
    )
    {
        double3 xformOp:translate = (-1, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
''',
}
CUBE = 'def Cube "Body"\n    {\n        double size = 1\n    }'
BAD = {  # file: (text, the error's words)
    "syntax.usda": ('#usda 1.0\ndef Xform "Sat" {\n', "unreadable"),
    "corrupt.usdc": (b"PXR-USDC\x00\x01garbage", "unreadable"),
    "no_default.usda": (f'#usda 1.0\ndef Xform "Sat"\n{{\n    {CUBE}\n}}\n', "no default prim"),
    "bare.usda": ("#usda 1.0\n", "no default prim"),
    "missing_default.usda": (f'#usda 1.0\n(\n    defaultPrim = "Nope"\n)\ndef Xform "Sat"\n'
                             f'{{\n    {CUBE}\n}}\n', "not a defined"),
    "over.usda": (f'#usda 1.0\n(\n    defaultPrim = "Sat"\n)\nover "Sat"\n{{\n    {CUBE}\n}}\n',
                  "not a defined"),
    "class.usda": (f'#usda 1.0\n(\n    defaultPrim = "Sat"\n)\nclass Xform "Sat"\n'
                   f'{{\n    {CUBE}\n}}\n', "not a defined"),
    "inactive.usda": (f'#usda 1.0\n(\n    defaultPrim = "Sat"\n)\ndef Xform "Sat" (active = '
                      f'false)\n{{\n    {CUBE}\n}}\n', "not a defined"),
    "nothing.usda": ('#usda 1.0\n(\n    defaultPrim = "Sat"\n)\ndef Xform "Sat"\n{\n'
                     '    def Scope "Empty"\n    {\n    }\n}\n', "no render geometry"),
    "guide.usda": ('#usda 1.0\n(\n    defaultPrim = "Sat"\n)\ndef Xform "Sat"\n{\n'
                   '    def Cube "Body"\n    {\n        uniform token purpose = "guide"\n    }\n'
                   '    def Cube "Proxy"\n    {\n        uniform token purpose = "proxy"\n    }\n'
                   '}\n', "no render geometry"),
    "invisible.usda": ('#usda 1.0\n(\n    defaultPrim = "Sat"\n)\ndef Xform "Sat"\n{\n'
                       '    token visibility = "invisible"\n'
                       f'    {CUBE}\n}}\n', "no render geometry"),
    "empty_mesh.usda": ('#usda 1.0\n(\n    defaultPrim = "Sat"\n)\ndef Xform "Sat"\n{\n'
                        '    def Mesh "Hull"\n    {\n    }\n}\n', "no render geometry"),
    "reset_root.usda": ('#usda 1.0\n(\n    defaultPrim = "Sat"\n)\ndef Xform "Sat"\n{\n'
                        '    double3 xformOp:translate = (0, 0, 1)\n'
                        '    uniform token[] xformOpOrder = ["!resetXformStack!", '
                        '"xformOp:translate"]\n'
                        f'    {CUBE}\n}}\n', "resetXformStack"),
    "reset_child.usda": ('#usda 1.0\n(\n    defaultPrim = "Sat"\n)\ndef Xform "Sat"\n{\n'
                         '    def Cube "Body"\n    {\n'
                         '        double3 xformOp:translate = (0, 0, 1)\n'
                         '        uniform token[] xformOpOrder = ["!resetXformStack!", '
                         '"xformOp:translate"]\n    }\n}\n', "resetXformStack"),
    "not_finite.usda": ('#usda 1.0\n(\n    defaultPrim = "Sat"\n)\ndef Xform "Sat"\n{\n'
                        '    double3 xformOp:translate = (inf, 0, 0)\n'
                        '    uniform token[] xformOpOrder = ["xformOp:translate"]\n'
                        f'    {CUBE}\n}}\n', "not finite"),
    "singular.usda": ('#usda 1.0\n(\n    defaultPrim = "Sat"\n)\ndef Xform "Sat"\n{\n'
                      '    float3 xformOp:scale = (0, 1, 1)\n'
                      '    uniform token[] xformOpOrder = ["xformOp:scale"]\n'
                      f'    {CUBE}\n}}\n', "singular"),
}
# accepted by check_usd, but not drawn quite as in its own stage: a reference brings the
# default prim alone, and USD drops (a warning) the relationship of Body to the sibling
# /Looks/Red; Inner's material, under the default prim, comes with it
OUTSIDE = ('#usda 1.0\n(\n    defaultPrim = "Sat"\n)\ndef Xform "Sat"\n{\n'
           '    def Cube "Body" (prepend apiSchemas = ["MaterialBindingAPI"])\n    {\n'
           '        rel material:binding = </Looks/Red>\n    }\n'
           '    def Cube "Inner" (prepend apiSchemas = ["MaterialBindingAPI"])\n    {\n'
           '        rel material:binding = </Sat/Looks/Blue>\n    }\n'
           '    def Scope "Looks"\n    {\n        def Material "Blue"\n        {\n        }\n'
           '    }\n}\ndef Scope "Looks"\n{\n    def Material "Red"\n    {\n    }\n}\n')
# a model with dome lights of its own, as Blender exports its world (env_light), one of them
# inside an instance, and a lamp
DOMES = '''#usda 1.0
(
    defaultPrim = "root"
)
class Xform "Unit"
{
    def Cube "Bar"
    {
        double size = 0.2
    }
    def DomeLight_1 "Sky"
    {
    }
}
def Xform "root"
{
    def Cube "Body"
    {
        double size = 1
    }
    def SphereLight "Lamp"
    {
    }
    def DomeLight "env_light"
    {
        float inputs:intensity = 1
    }
    def Xform "A" (
        instanceable = true
        references = </Unit>
    )
    {
    }
}
'''
# a URI no resolver here opens (an unknown scheme: fails at once, no network)
UNRESOLVED_URI = "oe-unresolved-test://nowhere.invalid/sat.usd"
# the built-in satellite: (size, centre) of its boxes, metres
BOXES = [((1.2, 1.2, 1.6), (0, 0, 0)), ((3.0, 0.04, 1.0), (-2.2, 0, 0)),
         ((3.0, 0.04, 1.0), (2.2, 0, 0)), ((0.5, 0.5, 0.1), (0, 0, 0.9))]  # fmt: skip
NAMES = ["Bus", "PanelLeft", "PanelRight", "Antenna"]
BODY = np.diag([1.0, 0.5, 0.25, 1.0])  # xform_root.usda's Body: its own ops, without the root
BODY[0, 3] = 0.5


def turn(axis, angle):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def formation_steps(files):
    """crossing_steps(2) (5 steps, a deputy with the target's model) and five more vehicles in
    the stage, each turned about a skew axis and moved every step: two built-in copies ("side"
    late: inactive at step 0, active at 1 and 3, left out at 4), one file by a relative and an
    absolute path, the Cube-root file and the nested one."""
    assets = {"side": "builtin", "wing": "builtin", "rel": "xform_root.usda",
              "abs": str(files / "xform_root.usda"), "cube": str(files / "cube_root.usda"),
              "truss": str(files / "nested.usda")}  # fmt: skip
    out = []
    for i, d in enumerate(crossing_steps(2, seconds=1.0, fps=5)):
        d = dict(d)
        objects = list(d["objects"])
        for k, (oid, asset) in enumerate(assets.items()):
            if oid == "side" and i == 4:
                continue  # left out
            rot = turn((0.3 + k, 1.0, 0.5 - k), 0.4 * (i + 1) + k)
            entry = {"id": oid, "frame": "stage", "asset": asset,
                     "position": [3.0 * k - 6, 2.0 * i - 4, 0.5 * k],
                     "quaternion_wxyz": matrix_to_quaternion(rot)}  # fmt: skip
            if oid == "side" and i in (0, 2):
                entry["active"] = False
            objects.append(entry)
        d["objects"] = objects
        out.append(d)
    return out


@pytest.fixture(scope="module")
def usd(tmp_path_factory):
    files = tmp_path_factory.mktemp("models")
    for name, text in GOOD.items():
        (files / name).write_text(text, encoding="utf-8")
    for name, (text, _) in BAD.items():
        if isinstance(text, bytes):
            (files / name).write_bytes(text)
        else:
            (files / name).write_text(text, encoding="utf-8")
    (files / "outside.usda").write_text(OUTSIDE, encoding="utf-8")
    (files / "domes.usda").write_text(DOMES, encoding="utf-8")
    steps = formation_steps(files)
    domes = [{**d, "objects": [{**d["objects"][0], "asset": "domes.usda"}]}
             for d in crossing_steps(2, seconds=0.2, fps=10)]  # fmt: skip
    outside = [{**d, "objects": [{**d["objects"][0], "asset": "outside.usda"}]}
               for d in crossing_steps(2, seconds=0.2, fps=10)]  # fmt: skip
    config = {"scenes": [{"steps": steps, "cwd": str(files)},
                         {"steps": steps, "cwd": str(files),
                          "target_usd": str(files / "mesh_root.usda")},
                         {"steps": outside, "cwd": str(files)},
                         {"steps": domes, "cwd": str(files),
                          "target_usd": str(files / "domes.usda")}],
              "parts_of": [(files / n).resolve().as_posix() for n in GOOD],
              "check": [str(files / n) for n in [*GOOD, *BAD, "outside.usda"]]
              + [UNRESOLVED_URI]}  # fmt: skip
    config_path = files / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    driver = files / "driver.py"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run([PYTHON, str(driver), str(ROOT), str(config_path)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=600, shell=os.name == "nt" and PYTHON.endswith(".bat"))
    line = next((x for x in done.stdout.splitlines() if x.startswith(MARK)), None)
    assert line, done.stdout[-3000:] + done.stderr[-3000:]
    out = json.loads(line[len(MARK):])
    out["files_dir"], out["steps"] = files, steps
    return out


def builtin_local(path):
    """A built-in box's transform in its satellite's frame (its scale is a float: 1e-6)."""
    size, centre = dict(zip(NAMES, BOXES, strict=True))[path.rsplit("/", 1)[1]]
    local = np.diag([*size, 1.0])
    local[:3, 3] = centre
    return local


def suffix_after(path, marker):
    return path[path.index(marker) + len(marker):]


def test_no_kit_was_started(usd):
    assert usd["modules"] == []


def test_files_are_checked_before_they_are_referenced(usd):
    files = usd["files_dir"]
    checks = usd["checks"]
    types = {"xform_root.usda": "Xform", "cube_root.usda": "Cube", "mesh_root.usda": "Mesh",
             "scope_root.usda": "Scope", "nested.usda": "Xform"}  # fmt: skip
    for name in GOOD:
        got = checks[str(files / name)]
        assert "ok" in got, (name, got)
        assert got["ok"]["type"] == types[name]  # the root's type, kept
    for name, (_, words) in BAD.items():
        got = checks[str(files / name)]
        assert "error" in got, (name, got)
        assert words in got["error"] and name in got["error"], (name, got)


def test_a_uri_is_checked_when_usd_resolves_it(usd):
    """A URI is opened by USD's asset resolver (under Kit, Isaac Sim's); one it cannot open
    is refused by check_usd with a ValueError naming it, as an unreadable file is."""
    got = usd["checks"][UNRESOLVED_URI]
    assert "error" in got and "unreadable" in got["error"] and UNRESOLVED_URI in got["error"]


def test_a_material_outside_the_default_prim_is_not_brought(usd):
    """check_usd accepts the file (its geometry is drawn), but the reference brings only the
    default prim: the part bound to the sibling /Looks/Red has no material in the scene (USD
    dropped the binding), the one bound under the default prim keeps its own."""
    assert "ok" in usd["checks"][str(usd["files_dir"] / "outside.usda")]
    deputy = usd["scenes"][2]["vehicles"]["deputy-01"]
    assert deputy["root_type"] == "Xform"
    # Body: no material (""); Inner: Blue, brought with the default prim (seen through the
    # instance: the vehicle's Model/Root)
    assert deputy["materials"] == ["", "/World/Objects/v0001_deputy_01/Model/Root/Looks/Blue"]


def test_the_models_dome_lights_are_left_out(usd):
    """RTX draws one dome light: the Earth's. The target's and the vehicles' models lose theirs
    (one inside an instance too) and keep their lamps and every part."""
    out = usd["scenes"][3]
    roots = ["/World/Objects/v0001_deputy_01/Model/Root", "/World/Target/Asset"]
    assert out["lights"] == [f"{r}/Lamp" for r in roots]
    assert out["drawn"] == sorted(f"{r}/{p}" for r in roots for p in ("Body", "A/Bar"))
    assert out["vehicles"]["deputy-01"]["instance"]


@pytest.mark.parametrize("scene", [0, 1], ids=["builtin-target", "mesh-target"])
def test_copies_share_one_prototype_and_keep_their_root(usd, scene):
    out = usd["scenes"][scene]
    v = out["vehicles"]
    builtin = ["side", "wing"] + (["deputy-01"] if scene == 0 else [])
    files_of = {"rel": "xform_root", "abs": "xform_root", "cube": "cube_root",
                "truss": "nested", **({"deputy-01": "mesh_root"} if scene == 1 else {})}
    assert all(e["instance"] and not e["posed_instance"] for e in v.values())
    groups = {}
    for oid, e in v.items():
        groups.setdefault(e["prototype"], []).append(oid)
    expected = [sorted(builtin), ["abs", "rel"], ["cube"], ["truss"]]
    if scene == 1:
        expected.append(["deputy-01"])
    assert sorted(sorted(g) for g in groups.values()) == sorted(expected)
    for e in v.values():  # the posed prim: its transform op and visibility, nothing else
        assert e["posed_ops"] == ["xformOp:transform"]
        assert e["posed_authored"] == ["visibility", "xformOp:transform", "xformOpOrder"]
        assert e["model_authored"] == []  # nothing of the model overridden
        assert e["model_type"] == "Xform"
    for oid, name in files_of.items():  # a file's root keeps its own type
        assert v[oid]["root_type"] == {"xform_root": "Xform", "cube_root": "Cube",
                                       "mesh_root": "Mesh", "nested": "Xform"}[name]
    for oid in builtin:  # the built-in copies' materials are their prototype's own
        assert v[oid]["root_type"] is None
        assert len(v[oid]["materials"]) == 3
        assert all(m.startswith(f"{v[oid]['prototype']}/Looks/") or "/Model/Looks/" in m
                   for m in v[oid]["materials"]), v[oid]["materials"]  # fmt: skip
    assert out["prototypes_traversed"] == [] and out["prototypes_class"]
    if scene == 1:
        assert out["target_asset_type"] == "Mesh"  # --target-usd's Mesh root kept as a Mesh


@pytest.mark.parametrize("scene", [0, 1], ids=["builtin-target", "mesh-target"])
def test_every_part_is_at_pose_x_root_x_part_and_hidden_when_inactive(usd, scene):
    out = usd["scenes"][scene]
    parts = {Path(p).name: v for p, v in usd["files"].items()}
    model_of = {"rel": "xform_root.usda", "abs": "xform_root.usda", "cube": "cube_root.usda",
                "truss": "nested.usda", **({"deputy-01": "mesh_root.usda"} if scene == 1
                                           else {})}  # fmt: skip
    for oid, initial in out["initial"].items():
        assert initial == ["invisible"], oid  # hidden at the start: the calibrations alone
    from orbital_worlds.steps import ObjectRoster, Step

    steps = [Step.from_dict(d, i) for i, d in enumerate(usd["steps"])]
    roster = ObjectRoster(steps[0])
    counted = 0
    for step, entry in zip(steps, out["steps"], strict=True):
        poses = dict(zip(roster.ids, roster.poses(step), strict=True))
        for oid, pose in poses.items():
            got = entry[oid]
            assert got["visibility"] == (["inherited"] if pose is not None else ["invisible"])
            if pose is None:
                continue
            assert np.allclose(got["world"], pose, atol=1e-9)
            if oid in model_of:
                expected = parts[model_of[oid]]
                assert len(got["parts"]) == len(expected)
                for path, m in got["parts"].items():
                    rel = "" if path.endswith("/Model/Root") else suffix_after(path,
                                                                               "/Model/Root")
                    root_part = np.array(expected[rel])
                    assert np.allclose(m, pose @ root_part, atol=1e-9), (oid, path)
                    if oid in ("rel", "abs") and rel == "/Body":  # metres from a root
                        # composed above the pose, or dropped
                        assert np.abs(np.subtract(m, root_part @ pose))[:3, 3].max() > 1
                        assert np.abs(np.subtract(m, pose @ BODY))[:3, 3].max() > 1
                    counted += 1
            else:  # a built-in copy: the built-in boxes, at its own pose
                assert len(got["parts"]) == 4
                for path, m in got["parts"].items():
                    assert np.allclose(m, pose @ builtin_local(path), atol=1e-6), (oid, path)
                    counted += 1
        if scene == 0:  # the target's boxes, at the target's pose
            for path, m in entry["_target"].items():
                assert np.allclose(m, step.target_pose @ builtin_local(path), atol=1e-6), path
    assert counted >= 60  # (parts x steps where active)


def test_the_shapes_corners(usd):
    v = usd["scenes"][0]["vehicles"]
    expected = []
    for size, centre in BOXES:
        lo, hi = np.subtract(centre, np.divide(size, 2)), np.add(centre, np.divide(size, 2))
        expected += [[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                     for z in (lo[2], hi[2])]  # fmt: skip
    expected = np.array(sorted(map(tuple, np.round(expected, 6))))
    for corners in [v[oid]["corners"] for oid in ("side", "wing", "deputy-01")] + [
            usd["scenes"][0]["target_corners"]]:  # (the boxes' scale is a float: 1e-6)
        assert np.allclose(sorted(map(tuple, np.round(corners, 6))), expected, atol=1e-6)
    # the Cube root: its 1.5 m cube through its own transform (a quarter turn about Z, moved)
    corners = np.array(v["cube"]["corners"])
    root = np.array([[0, -1, 0, 0.25], [1, 0, 0, -2], [0, 0, 1, 0.5], [0, 0, 0, 1.0]])
    cube = np.array([[x, y, z, 1.0] for x in (-0.75, 0.75) for y in (-0.75, 0.75)
                     for z in (-0.75, 0.75)])  # fmt: skip
    moved = (root @ cube.T).T
    assert np.allclose(corners.min(axis=0), moved.min(axis=0), atol=1e-9)
    assert np.allclose(corners.max(axis=0), moved.max(axis=0), atol=1e-9)
    # the nested instances' bars counted (instance proxies): two shapes, 16 corners
    assert len(v["truss"]["corners"]) == 16
    assert v["rel"]["corners"] == v["abs"]["corners"]
