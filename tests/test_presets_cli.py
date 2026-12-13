"""The examples' options as the examples themselves parse them, on the CPU and without their
engines (no Blender, MuJoCo or Isaac Sim): each engine's presets (iterate the default, every
preset's settings applied and still overridden by their own option, production Blender's
alone), their help, Blender's warning when production lacks --compose or --tiles, Cycles at 128
samples with the exact Earth from options alone (--no-render-box), the command
orbit_target_video.py gives Blender, and the video scripts' --x264-preset (--preset, its former
name, still accepted)."""

import argparse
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


def engine(name):
    """An engine's module that imports and stops the example on its first use."""
    module = types.ModuleType(name)

    def use(attribute):
        if attribute.startswith("__"):  # (Python's own lookups: inspect, pickle, ...)
            raise AttributeError(attribute)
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
    for module, stand_in in dict(modules).items():
        monkeypatch.setitem(sys.modules, module, stand_in)
    path = EXAMPLES / f"{name}.py"
    globals_ = {"__name__": "__main__", "__file__": str(path)}
    with pytest.raises((Stop, SystemExit)):
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), globals_)
    return globals_, parsed[-1] if parsed else None


# each engine's example: its arguments before its own (Blender's after "--"), its engine's modules
ENGINES = {"blender_render_target": (["--"], {"bpy": engine("bpy"), "mathutils": mock.MagicMock()}),
           "mujoco_render_target": ([], {"mujoco": mock.MagicMock()}),
           "isaac_render_target": ([], {})}  # fmt: skip
PRESETS = {"blender_render_target": ("iterate", "production"),
           "mujoco_render_target": ("iterate",),
           "isaac_render_target": ("iterate",)}  # fmt: skip


def engine_run(monkeypatch, name, *argv, stop_at_parse=True):
    before, modules = ENGINES[name]
    return run(monkeypatch, name, [*before, "--output", "out", *argv], modules, stop_at_parse)


@pytest.mark.parametrize("name", ENGINES)
def test_iterate_is_the_default_and_production_blenders_alone(monkeypatch, name):
    example, a = engine_run(monkeypatch, name)
    assert tuple(example["PRESETS"]) == PRESETS[name]  # iterate first: where to start
    assert a.preset == "iterate"
    for key, value in example["PRESETS"]["iterate"].items():
        assert getattr(a, key) == value, key


@pytest.mark.parametrize("name, preset", [(n, p) for n in ENGINES for p in PRESETS[n]])
def test_a_preset_sets_its_settings_and_an_option_given_still_wins(monkeypatch, name, preset):
    example, a = engine_run(monkeypatch, name, "--preset", preset)
    settings = example["PRESETS"][preset]
    for key, value in settings.items():
        assert getattr(a, key) == value, key
    if preset == "production":  # iterate's render, the composed Earth's settings its own
        assert settings == dict(example["PRESETS"]["iterate"], compose_supersample=2,
                                compose_supersample_where="all", server_tiled_px=7168,
                                server_vram=13.0)  # fmt: skip
    other = {"exact": "realtime", "realtime": "exact"}[settings["earth_quality"]]
    _, a = engine_run(monkeypatch, name, "--preset", preset, "--earth-quality", other)
    assert a.earth_quality == other
    assert all(getattr(a, k) == v for k, v in settings.items() if k != "earth_quality")


@pytest.mark.parametrize("name", ENGINES)
def test_the_help_says_iterate_is_where_to_start_and_production_blenders(monkeypatch, capsys,
                                                                          name):
    _, a = engine_run(monkeypatch, name, "--help")
    assert a is None
    text = " ".join(capsys.readouterr().out.split())
    assert "reference configuration" not in text  # (iterate is not the reference)
    assert "recommended" not in text
    assert "iterate (the default, where to start" in text
    if name == "blender_render_target":
        assert "production (Blender only, results and videos to keep" in text
    else:
        assert "production is the Blender example's alone" in text


@pytest.mark.parametrize("name, gone", [("blender_render_target", "production_v2"),
                                        ("mujoco_render_target", "production"),
                                        ("isaac_render_target", "production")])
def test_a_preset_an_engine_does_not_have_is_refused(monkeypatch, capsys, name, gone):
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


def test_orbit_target_videos_blender_command_is_its_own_fixed_settings(monkeypatch):
    video, a = video_run(monkeypatch, "orbit_target_video")
    shot = {key: getattr(a, key) for key in video["SHOT"]}
    command = video["blender_command"](a, shot, Path("out"), Path("out") / "steps.jsonl")
    assert "--preset" not in command
    _, b = engine_run(monkeypatch, "blender_render_target",
                      *command[command.index("--") + 1:])
    assert b.preset == "iterate"  # (the parser's default, every setting of it given)
    assert {key: getattr(b, key) for key in CYCLES_128} == dict(CYCLES_128, samples=64)
    assert b.compose and b.drop_raw and b.compose_supersample == 2
    assert b.compose_scale == 1.0 and b.compose_supersample_where == "all"
    assert b.server_vram == 11.0 and b.server_tiled_px is None


@pytest.mark.parametrize("given, missing", [([], "--compose"), (["--compose"], "--tiles"),
                                            (["--compose", "--tiles", "tiles"], None)])
def test_production_warns_of_what_does_not_apply_and_runs(monkeypatch, capsys, given,
                                                         missing):
    example, _ = engine_run(monkeypatch, "blender_render_target", "--preset", "production",
                            *given, stop_at_parse=False)
    assert "SCALE" in example  # past the options: on to the scene (the run is not refused)
    warnings = [line for line in capsys.readouterr().err.splitlines()
                if line.startswith("warning: --preset production")]
    assert len(warnings) == (missing is not None)
    if missing:
        assert f"without {missing}" in warnings[0]


@pytest.mark.parametrize("given", [["--preset", "iterate"],
                                   ["--engine", "cycles", "--no-render-box", "--earth-quality",
                                    "exact"]])  # fmt: skip
def test_other_settings_warn_of_nothing(monkeypatch, capsys, given):
    example, _ = engine_run(monkeypatch, "blender_render_target", *given, stop_at_parse=False)
    assert "SCALE" in example
    assert "warning" not in capsys.readouterr().err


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
