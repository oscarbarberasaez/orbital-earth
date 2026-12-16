"""The examples' options as the examples themselves parse them, on the CPU and without their
engines (no Blender, MuJoCo or Isaac Sim): each engine's presets (iterate the default and
production, the same in the three, every preset's settings applied; each of production's
settings, iterate's included, still overridden by its own option, without and with --compose
and --tiles, in the options the example reaches its engine with: the namespace its parser
returned and, in Blender and Isaac Sim, also the module's global `args` it goes on with, while
MuJoCo's options are local to its main() and only the namespace is seen; iterate's
--earth-quality by its own as parsed), their help, the warning when production lacks --compose or
--tiles (its text, with --compose missing the --server-vram the server still starts with, the
preset's or one given), the server calls passing the composed Earth's settings on (read from
each example's source, not run), Isaac Sim's error answer `errors` bound once in its module's
own scope (read from its source, not run), Isaac Sim's --drop-raw with production, Cycles at
128 samples with the exact Earth from options alone (--no-render-box), the command
orbit_target_video.py gives Blender (Blender's production with --server-reuse none, the
video's, or world when given; its --server-vram and --server-handover only when given), the
server's reuse (--server-reuse: none by default and with iterate, world with production, either
given wins) and its re-anchoring (--server-reanchor: the server's default by default and with
iterate, whole with production, either given wins) and the video scripts' --x264-preset
(--preset, its former name, still accepted). The examples are run only up to their first use of
the engine: what they do after it, the server's start included, is not run, and an options
object made later than that first use is not seen."""

import argparse
import ast
import re
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
PARSE_ARGS = argparse.ArgumentParser.parse_args  # (patched in each run, called through)


class Stop(BaseException):
    """Raised once the example has parsed its options, or where it first uses its engine (a
    BaseException: no `except Exception` of the example catches it)."""


USED = []  # the engines' modules used, in order: "<module>.<attribute>"


def engine(name):
    """An engine's module that imports and stops the example on its first use (recorded in
    USED)."""
    module = types.ModuleType(name)

    def use(attribute):
        if attribute.startswith("__"):  # (Python's own lookups: inspect, pickle, ...)
            raise AttributeError(attribute)
        USED.append(f"{name}.{attribute}")
        raise Stop(f"{name}.{attribute}")

    module.__getattr__ = use
    return module


def run(monkeypatch, name, argv, modules=(), stop_at_parse=True):
    """Run examples/<name>.py as a script with `argv` until it parses its options (or, without
    `stop_at_parse`, until it first uses its engine): its globals and the options parsed (None
    when it exits, as with --help)."""
    parsed = []

    def recorded(self, args=None, namespace=None):
        parsed.append(PARSE_ARGS(self, args, namespace))
        if stop_at_parse:
            raise Stop("parsed")
        return parsed[-1]

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", recorded)
    monkeypatch.setattr(sys, "argv", [f"{name}.py", *map(str, argv)])
    # as `python examples/<name>.py` runs it: its folder first (its modules beside it); the
    # examples then put the repository first
    monkeypatch.setattr(sys, "path", [str(EXAMPLES), *sys.path])
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)  # (Isaac Sim's sets its own)
    for module, stand_in in dict(modules).items():
        monkeypatch.setitem(sys.modules, module, stand_in)
    path = EXAMPLES / f"{name}.py"
    globals_ = {"__name__": "__main__", "__file__": str(path)}
    with pytest.raises((Stop, SystemExit)):
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), globals_)
    return globals_, parsed[-1] if parsed else None


# each engine's example: its arguments before its own (Blender's after "--"), its engine's modules
# (each stops the example where it first uses it: Blender's scene, MuJoCo's model, Isaac's Kit)
ENGINES = {"blender_render_target": (["--"], {"bpy": engine("bpy"), "mathutils": mock.MagicMock()}),
           "mujoco_render_target": ([], {"mujoco": engine("mujoco")}),
           "isaac_render_target": ([], {"isaacsim": engine("isaacsim")})}  # fmt: skip
ENGINE_MODULE = {"blender_render_target": "bpy", "mujoco_render_target": "mujoco",
                 "isaac_render_target": "isaacsim"}  # fmt: skip
PRESETS = ("iterate", "production")  # the same in the three engines, iterate first


def engine_run(monkeypatch, name, *argv, stop_at_parse=True):
    before, modules = ENGINES[name]
    return run(monkeypatch, name, [*before, "--output", "out", *argv], modules, stop_at_parse)


@pytest.mark.parametrize("name", ENGINES)
def test_iterate_is_the_default_and_production_the_other_in_every_engine(monkeypatch, name):
    example, a = engine_run(monkeypatch, name)
    assert tuple(example["PRESETS"]) == PRESETS  # iterate first: where to start
    assert a.preset == "iterate"
    for key, value in example["PRESETS"]["iterate"].items():
        assert getattr(a, key) == value, key
    assert a.server_handover == "prefetch"  # (the server's default, production's too)
    assert a.server_reuse == "none"  # (the server's default: iterate's frames unchanged)
    assert a.server_reanchor is None  # (not passed: the server's default)


@pytest.mark.parametrize("name, preset", [(n, p) for n in ENGINES for p in PRESETS])
def test_a_preset_sets_its_settings_and_an_option_given_still_wins(monkeypatch, name, preset):
    example, a = engine_run(monkeypatch, name, "--preset", preset)
    settings = example["PRESETS"][preset]
    for key, value in settings.items():
        assert getattr(a, key) == value, key
    if preset == "production":  # iterate's render, the composed Earth's settings its own
        assert settings == dict(example["PRESETS"]["iterate"], compose_supersample=2,
                                compose_supersample_where="all", server_tiled_px=7168,
                                server_vram=13.0, server_reuse="world",
                                server_reanchor="whole")  # fmt: skip
    assert a.server_handover == "prefetch"  # (neither preset sets it: the server's default)
    other = {"exact": "realtime", "realtime": "exact"}[settings["earth_quality"]]
    _, a = engine_run(monkeypatch, name, "--preset", preset, "--earth-quality", other)
    assert a.earth_quality == other
    assert all(getattr(a, k) == v for k, v in settings.items() if k != "earth_quality")


# each engine's production settings (iterate's included), each with its own option given another
# value: (setting, the option's arguments, the value then parsed)
OWN_OPTIONS = {"all": [("earth_quality", ["--earth-quality", "exact"], "exact"),
                       ("compose_supersample", ["--compose-supersample", "1"], 1),
                       ("compose_supersample_where", ["--compose-supersample-where", "grazing"],
                        "grazing"),
                       ("server_tiled_px", ["--server-tiled-px", "4096"], 4096),
                       ("server_vram", ["--server-vram", "10"], 10.0),
                       ("server_reuse", ["--server-reuse", "none"], "none"),
                       ("server_reanchor", ["--server-reanchor", "spread"], "spread")],
               "blender_render_target": [("engine", ["--engine", "cycles"], "cycles"),
                                         ("samples", ["--samples", "64"], 64),
                                         ("render_box", ["--no-render-box"], False)],
               "mujoco_render_target": [],
               "isaac_render_target": [("subframes", ["--subframes", "16"], 16),
                                       ("spp", ["--spp", "32"], 32)]}  # fmt: skip


@pytest.mark.parametrize("name", ENGINES)
def test_every_production_setting_has_its_own_option_here(monkeypatch, name):
    """OWN_OPTIONS lists every setting of the engine's production (none left out, none extra):
    the next test then covers each of them."""
    example, _ = engine_run(monkeypatch, name)
    listed = [key for key, _, _ in OWN_OPTIONS["all"] + OWN_OPTIONS[name]]
    assert sorted(listed) == sorted(example["PRESETS"]["production"])


OWN_OPTION_CASES = [(n, *own) for n in ENGINES for own in OWN_OPTIONS["all"] + OWN_OPTIONS[n]]


@pytest.mark.parametrize("context", [[], ["--compose", "--tiles", "tiles"]],
                         ids=["globe", "globe-compose-tiles"])
@pytest.mark.parametrize("name, key, given, value", OWN_OPTION_CASES)
def test_each_production_setting_gives_way_to_its_own_option(monkeypatch, name, key, given,
                                                             value, context):
    """--preset production with one setting's own option given another value, with --globe and
    either without --compose or with --compose and --tiles, the example run on until it first
    uses its engine: in the namespace its parser returned, as it is then (whatever the example
    changed in that object after parsing shows), that setting is the option's value and every
    other setting stays production's. In Blender and Isaac Sim the same holds for the module's
    global `args` at that point, the options the example goes on with (so a new options object
    bound to `args` before the engine's first use is seen too). In MuJoCo the options are a local
    of main(), not reachable from here: an object that replaced them there would not be seen.
    Nothing after the engine's first use is checked."""
    example, a = run_to_engine(monkeypatch, name, "--preset", "production", *context, *given)
    settings = example["PRESETS"]["production"]
    assert value != settings[key]  # (the option really changes it)
    seen = [a] if name == "mujoco_render_target" else [a, example["args"]]
    for options in seen:
        assert getattr(options, key) == value
        assert all(getattr(options, k) == v for k, v in settings.items() if k != key)


@pytest.mark.parametrize("context", [[], ["--compose", "--tiles", "tiles"]],
                         ids=["globe", "globe-compose-tiles"])
@pytest.mark.parametrize("name", ENGINES)
def test_production_takes_the_servers_handover_and_single_when_given(monkeypatch, name, context):
    """--preset production leaves the server's handover at its default, prefetch; with
    --server-handover single given, that is single and every production setting stays the
    preset's (seen as in the test above, run on until the engine's first use)."""
    example, a = run_to_engine(monkeypatch, name, "--preset", "production", *context)
    assert a.server_handover == "prefetch"
    example, a = run_to_engine(monkeypatch, name, "--preset", "production", *context,
                               "--server-handover", "single")
    settings = example["PRESETS"]["production"]
    for options in [a] if name == "mujoco_render_target" else [a, example["args"]]:
        assert options.server_handover == "single"
        assert all(getattr(options, k) == v for k, v in settings.items())


@pytest.mark.parametrize("name", ENGINES)
def test_the_servers_reuse_is_productions_and_an_option_of_iterate(monkeypatch, name):
    """--server-reuse: none with iterate (the default), world with production; given, it wins
    with either preset and nothing else of the preset changes."""
    for preset, reuse in (("iterate", "none"), ("production", "world")):
        example, a = engine_run(monkeypatch, name, "--preset", preset)
        assert a.server_reuse == reuse
        other = {"none": "world", "world": "none"}[reuse]
        _, a = engine_run(monkeypatch, name, "--preset", preset, "--server-reuse", other)
        assert a.server_reuse == other
        settings = example["PRESETS"][preset]
        assert all(getattr(a, k) == v for k, v in settings.items() if k != "server_reuse")


@pytest.mark.parametrize("name", ENGINES)
def test_productions_lattice_is_anchored_again_whole_and_spread_is_an_option(monkeypatch, name):
    """--server-reanchor: not set with iterate (None: the server's default, spread), whole with
    production (one ring of samples); given, it wins with either preset and nothing else of the
    preset changes."""
    for preset, reanchor, other in (("iterate", None, "whole"), ("production", "whole", "spread")):
        example, a = engine_run(monkeypatch, name, "--preset", preset)
        assert a.server_reanchor == reanchor
        _, a = engine_run(monkeypatch, name, "--preset", preset, "--server-reanchor", other)
        assert a.server_reanchor == other
        settings = example["PRESETS"][preset]
        assert all(getattr(a, k) == v for k, v in settings.items() if k != "server_reanchor")


# the keyword arguments that carry the composed Earth's settings to the Earth server, per call,
# and the options they come from
SERVER_CALLS = {"start": {"tiled_px": "server_tiled_px", "vram": "server_vram",
                          "handover": "server_handover", "reuse": "server_reuse",
                          "reanchor": "server_reanchor"},
                "earth": {"supersample": "compose_supersample",
                          "supersample_where": "compose_supersample_where"},
                "compose": {"supersample": "compose_supersample",
                            "supersample_where": "compose_supersample_where"}}  # fmt: skip
OWNERS = {"start": "EarthServer", "earth": "server", "compose": "server"}


@pytest.mark.parametrize("name", ENGINES)
def test_the_server_calls_pass_the_composed_earths_settings_on(name):
    """Read from the example's source, not run (its syntax tree: the calls come after its engine's
    first use, which these tests cannot pass): it has at least one EarthServer.start, one
    server.earth and one server.compose call, and each of them passes the settings as keywords
    taken from the parsed options (`a.<option>` or `args.<option>`): start's tiled_px, vram,
    handover, reuse and reanchor from --server-tiled-px, --server-vram, --server-handover,
    --server-reuse and --server-reanchor, earth's and compose's
    supersample and supersample_where from --compose-supersample and
    --compose-supersample-where."""
    path = EXAMPLES / f"{name}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    seen = dict.fromkeys(SERVER_CALLS, 0)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in SERVER_CALLS and isinstance(node.func.value, ast.Name)
                and node.func.value.id == OWNERS[node.func.attr]):  # fmt: skip
            continue
        call = f"{name}.py:{node.lineno} {OWNERS[node.func.attr]}.{node.func.attr}"
        seen[node.func.attr] += 1
        keywords = {k.arg: k.value for k in node.keywords}
        for keyword, option in SERVER_CALLS[node.func.attr].items():
            value = keywords.get(keyword)
            assert value is not None, f"{call}: no {keyword}="
            assert (isinstance(value, ast.Attribute) and value.attr == option
                    and isinstance(value.value, ast.Name)
                    and value.value.id in ("a", "args")), f"{call}: {keyword}={ast.unparse(value)}"
    assert all(seen.values()), seen


def module_bindings(tree, name):
    """The nodes of a module's syntax tree that bind or unbind `name` in the module's own scope:
    an assignment of any kind (augmented, annotated, unpacked, starred, `:=` outside a function,
    the comprehension's included), `del`, a `for` or `with ... as` target, `except ... as`, an
    import as that name, a `def` or `class` of that name, a `match` capture, and the same inside a
    function that declares the name `global`. A function's, a lambda's, a class body's or a
    comprehension's own variables are their own scope, not the module's."""
    found = []

    def binds(node):
        if isinstance(node, ast.Name):
            return node.id == name and isinstance(node.ctx, (ast.Store, ast.Del))
        if isinstance(node, ast.alias):
            return (node.asname or node.name.split(".")[0]) == name
        if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.ClassDef)):  # fmt: skip
            return node.name == name
        return isinstance(node, ast.MatchMapping) and node.rest == name

    def visit(node, module, walrus):
        # module: a binding here is the module's; walrus: a `:=` here binds the module's name
        if module and binds(node):
            found.append(node)
        if walrus and not module and isinstance(node, ast.NamedExpr) and node.target.id == name:
            found.append(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            body = node.body if isinstance(node.body, list) else [node.body]
            declared = any(isinstance(n, ast.Global) and name in n.names
                           for b in body for n in ast.walk(b))
            for child in ast.iter_child_nodes(node):
                visit(child, declared, declared)
        elif isinstance(node, ast.ClassDef):
            for child in ast.iter_child_nodes(node):
                visit(child, False, False)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.comprehension):  # (its target is the comprehension's)
                    visit(child.iter, module, walrus)
                    for test in child.ifs:
                        visit(test, False, walrus)
                else:
                    visit(child, False, walrus)
        else:
            for child in ast.iter_child_nodes(node):
                visit(child, module, walrus)

    visit(tree, True, True)
    return found


def test_isaacs_error_answer_is_bound_once_in_its_modules_scope():
    """Read from examples/isaac_render_target.py's source, not run (Kit, Replicator and the
    calibrations come first): in the module's own scope the name `errors` is bound exactly once,
    by `errors = ErrorAnswer(...).install()`, and never bound again or deleted (see
    module_bindings for what counts). The module-level code after it uses `errors.closers`,
    `errors.app`, `errors.name` and `errors.install()`: a module-level list once named `errors`
    hid the error answer and every run with --globe failed at `errors.closers.append(...)`. What
    it does not check: that the uses run, or a rebinding made at run time (through `globals()`,
    `exec` or the module's attributes)."""
    tree = ast.parse((EXAMPLES / "isaac_render_target.py").read_text(encoding="utf-8"))
    bindings = module_bindings(tree, "errors")
    assert len(bindings) == 1, [f"l. {b.lineno}: {ast.unparse(b)}" for b in bindings]
    bound = bindings[0]
    assignment = next(n for n in tree.body
                      if isinstance(n, ast.Assign) and bound in n.targets)  # fmt: skip
    call = assignment.value
    assert (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and call.func.attr == "install" and isinstance(call.func.value, ast.Call)
            and isinstance(call.func.value.func, ast.Name)
            and call.func.value.func.id == "ErrorAnswer"), ast.unparse(assignment)


@pytest.mark.parametrize("name", ENGINES)
def test_the_help_says_iterate_is_where_to_start_and_production_results_to_keep(monkeypatch,
                                                                                 capsys, name):
    _, a = engine_run(monkeypatch, name, "--help")
    assert a is None
    text = " ".join(capsys.readouterr().out.split())
    assert "reference configuration" not in text  # (iterate is not the reference)
    assert "recommended" not in text
    assert "iterate (the default, where to start" in text
    assert "production (results and videos to keep" in text
    assert "Blender only" not in text and "the Blender example's alone" not in text
    for option in ("--server-tiled-px", "--compose-supersample", "--compose-supersample-where",
                   "--server-reuse", "--server-reanchor"):
        assert option in text


@pytest.mark.parametrize("name", ENGINES)
@pytest.mark.parametrize("gone", ["production_v2"])
def test_a_preset_the_engines_do_not_have_is_refused(monkeypatch, capsys, name, gone):
    _, a = engine_run(monkeypatch, name, "--preset", gone)
    assert a is None  # argparse's error: exit code 2
    assert f"invalid choice: '{gone}'" in capsys.readouterr().err


# Cycles at 128 samples with the exact Earth, from options alone (OptiX's denoiser and the scale
# 1 the parser's defaults); what Blender's iterate is measured against
CYCLES_128 = {"engine": "cycles", "samples": 128, "denoiser": "optix", "render_box": False,
              "render_scale": 1.0, "earth_quality": "exact"}  # fmt: skip


def test_no_render_box_and_cycles_at_128_samples_from_options(monkeypatch):
    _, a = engine_run(monkeypatch, "blender_render_target", "--no-render-box")
    assert a.preset == "iterate" and a.render_box is False and a.engine == "eevee"
    _, a = engine_run(monkeypatch, "blender_render_target", "--engine", "cycles", "--samples",
                      "128", "--no-render-box", "--earth-quality", "exact")
    assert {key: getattr(a, key) for key in CYCLES_128} == CYCLES_128
    assert a.compose_supersample == 1 and a.server_tiled_px is None
    _, a = engine_run(monkeypatch, "blender_render_target", "--no-render-box", "--render-box")
    assert a.render_box is True  # the last one given wins


# Blender's production as orbit_target_video.py gives it: iterate's render (EEVEE drawn off
# screen, 4 samples, the target's box, the realtime Earth), 2 x 2 rays in every pixel, the
# preset's reuse left out (--server-reuse none, the video's: its wide view with the limb across
# it is faster without), the 7168-texel patch, 13 GB, the server's default handover, prefetch
PRODUCTION = {"engine": "eevee", "samples": 4, "render_box": True, "earth_quality": "realtime",
              "compose_supersample": 2, "compose_supersample_where": "all",
              "server_tiled_px": 7168, "server_vram": 13.0,
              "server_handover": "prefetch", "server_reuse": "none"}  # fmt: skip


def blender_from_video(monkeypatch, *argv):
    """The command orbit_target_video.py gives Blender (its options `argv`), and Blender's
    options as its parser gives them from it."""
    video, a = video_run(monkeypatch, "orbit_target_video", *argv)
    shot = {key: getattr(a, key) for key in video["SHOT"]}
    command = video["blender_command"](a, shot, Path("out"), Path("out") / "steps.jsonl")
    _, b = engine_run(monkeypatch, "blender_render_target",
                      *command[command.index("--") + 1:])
    return command, b


def test_orbit_target_videos_blender_command_is_blenders_production(monkeypatch):
    command, b = blender_from_video(monkeypatch)
    assert command[command.index("--preset") + 1] == "production"
    assert "--server-vram" not in command and "--samples" not in command
    assert "--server-handover" not in command and "--server-reanchor" not in command
    assert command[command.index("--server-reuse") + 1] == "none"
    assert b.preset == "production"
    assert {key: getattr(b, key) for key in PRODUCTION} == PRODUCTION
    assert b.compose and b.drop_raw and b.compose_scale == 1.0  # (the shot's and the script's)


def test_orbit_target_videos_server_vram_given_wins(monkeypatch):
    command, b = blender_from_video(monkeypatch, "--server-vram", "11")
    assert command[command.index("--server-vram") + 1] == "11.0"
    assert b.preset == "production" and b.server_vram == 11.0 and b.server_tiled_px == 7168


def test_orbit_target_videos_server_handover_given_wins(monkeypatch):
    command, b = blender_from_video(monkeypatch, "--server-handover", "single")
    assert command[command.index("--server-handover") + 1] == "single"
    assert b.preset == "production" and b.server_handover == "single"
    assert b.server_vram == 13.0 and b.server_tiled_px == 7168


@pytest.mark.parametrize("reuse", ["none", "world"])
def test_orbit_target_videos_server_reuse_given_wins(monkeypatch, reuse):
    command, b = blender_from_video(monkeypatch, "--server-reuse", reuse)
    assert command[command.index("--server-reuse") + 1] == reuse
    assert b.preset == "production" and b.server_reuse == reuse
    assert b.server_vram == 13.0 and b.server_tiled_px == 7168 and b.compose_supersample == 2


def test_orbit_target_video_has_no_samples_option(monkeypatch, capsys):
    _, a = video_run(monkeypatch, "orbit_target_video", "--samples", "64")
    assert a is None  # argparse's error: exit code 2
    assert "unrecognized arguments: --samples" in capsys.readouterr().err


def run_to_engine(monkeypatch, name, *argv):
    """The example run on past its options until it first uses its engine (USED: that use; the
    run not refused), with a global product named (Isaac Sim's --compose needs one): its globals
    and its options as they are then (the namespace its parser returned, the same object it goes
    on with, so anything it changed in it after parsing shows)."""
    USED.clear()
    example, a = engine_run(monkeypatch, name, "--globe", "globe", *argv, stop_at_parse=False)
    assert len(USED) == 1 and USED[0].split(".")[0] == ENGINE_MODULE[name], USED
    return example, a


@pytest.mark.parametrize("name", ENGINES)
@pytest.mark.parametrize("given, missing", [([], "--compose"), (["--compose"], "--tiles"),
                                            (["--compose", "--tiles", "tiles"], None)])
def test_production_warns_of_what_does_not_apply_and_runs(monkeypatch, capsys, name, given,
                                                         missing):
    run_to_engine(monkeypatch, name, "--preset", "production", *given)
    warnings = [line for line in capsys.readouterr().err.splitlines()
                if line.startswith("warning: --preset production")]
    assert len(warnings) == (missing is not None)
    if missing:
        assert f"without {missing}" in warnings[0]
    if missing == "--compose":  # (the server of --globe, its budget as given: 13, not 13.0)
        assert re.search(r"though with --globe the Earth server still starts with "
                         r"--server-vram 13(?![.\d])", warnings[0]), warnings[0]


@pytest.mark.parametrize("name", ENGINES)
def test_production_without_compose_warns_of_the_server_vram_given(monkeypatch, capsys, name):
    """With --server-vram given, the warning of production without --compose names that budget,
    not the preset's 13."""
    _, a = run_to_engine(monkeypatch, name, "--preset", "production", "--server-vram", "10")
    assert a.server_vram == 10.0
    warnings = [line for line in capsys.readouterr().err.splitlines()
                if line.startswith("warning: --preset production")]
    assert len(warnings) == 1 and "without --compose" in warnings[0]
    assert re.search(r"though with --globe the Earth server still starts with "
                     r"--server-vram 10(?![.\d])", warnings[0]), warnings[0]
    assert "--server-vram 13" not in warnings[0]


@pytest.mark.parametrize("name", ENGINES)
def test_production_without_tiles_warns_of_the_patch_options_given(monkeypatch, capsys, name):
    """Without --tiles, the warning names the patch's side and handover as given, not the
    preset's 7168 and the server's prefetch."""
    run_to_engine(monkeypatch, name, "--preset", "production", "--compose",
                  "--server-tiled-px", "4096", "--server-handover", "single")
    warnings = [line for line in capsys.readouterr().err.splitlines()
                if line.startswith("warning: --preset production")]
    assert len(warnings) == 1 and "without --tiles" in warnings[0]
    assert "--server-tiled-px 4096 and --server-handover single do nothing" in warnings[0]
    assert "7168" not in warnings[0] and "prefetch" not in warnings[0]


@pytest.mark.parametrize("name", ENGINES)
def test_iterate_warns_of_nothing(monkeypatch, capsys, name):
    run_to_engine(monkeypatch, name, "--preset", "iterate", "--compose")
    assert "warning" not in capsys.readouterr().err


def test_blenders_cycles_options_warn_of_nothing(monkeypatch, capsys):
    example, _ = run_to_engine(monkeypatch, "blender_render_target", "--engine", "cycles",
                               "--no-render-box", "--earth-quality", "exact")
    assert "SCALE" in example  # past the options: on to the scene
    assert "warning" not in capsys.readouterr().err


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("given, dropped", [(["--compose"], True), ([], False),
                                            (["--compose", "--no-drop-raw"], False)])
def test_isaacs_presets_drop_the_raw_frames_with_compose(monkeypatch, preset, given, dropped):
    # production is iterate's render: its --drop-raw with --compose too, --no-drop-raw still wins
    example, _ = run_to_engine(monkeypatch, "isaac_render_target", "--preset", preset, *given)
    assert example["args"].drop_raw is dropped


# the video scripts: their required options
VIDEOS = {"render_orbit": ["--globe", "globe", "--output", "out"],
          "orbit_target_video": ["--output", "out", "--asset", "sat.blend", "--globe", "globe",
                                 "--server-python", "python"]}  # fmt: skip


def video_run(monkeypatch, name, *argv):
    modules = {}
    if name == "render_orbit":
        pytest.importorskip("torch")
        try:
            import cv2  # noqa: F401
        except ImportError:  # it writes its JPEGs with it, not needed here
            modules["cv2"] = types.ModuleType("cv2")
    return run(monkeypatch, name, [*VIDEOS[name], *argv], modules)


@pytest.mark.parametrize("name", VIDEOS)
@pytest.mark.parametrize("given, preset", [([], "medium"), (["--x264-preset", "slow"], "slow"),
                                           (["--preset", "veryslow"], "veryslow")])
def test_x264_preset_and_its_former_name(monkeypatch, name, given, preset):
    _, a = video_run(monkeypatch, name, *given)
    assert a.preset == preset  # (the same destination: run.json's "preset", ffmpeg's -preset)


@pytest.mark.parametrize("name", VIDEOS)
def test_the_help_shows_x264_preset_first(monkeypatch, capsys, name):
    video_run(monkeypatch, name, "--help")
    out = capsys.readouterr().out
    # the option's own line, its names in order (Python >= 3.13 gives the metavar once)
    assert re.search(r"^  --x264-preset( [A-Z]+)?, --preset\b", out, re.MULTILINE)


def test_render_orbits_encoder_takes_the_x264_preset_under_either_name(monkeypatch):
    example, new = video_run(monkeypatch, "render_orbit", "--x264-preset", "slow")
    _, old = video_run(monkeypatch, "render_orbit", "--preset", "slow")
    command = ["-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p"]
    assert example["encoder_args"](new, True) == example["encoder_args"](old, True) == command
    _, nvenc = video_run(monkeypatch, "render_orbit", "--encoder", "h264_nvenc", "--preset", "slow")
    assert example["encoder_args"](nvenc, True)[:4] == ["-c:v", "h264_nvenc", "-preset", "p7"]
