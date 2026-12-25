"""The name until 2.0.0, orbital_earth, still works and is the same package."""

import subprocess
import sys
from pathlib import Path

from orbital_worlds._core import setting

ROOT = Path(__file__).resolve().parents[1]


def _python(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)


def test_the_old_name_is_the_same_package_and_warns():
    run = _python("-c", """
import orbital_earth
import orbital_earth.moon.frames as old
from orbital_earth.frames import Camera
from orbital_earth import Camera as lazy
import orbital_worlds.frames
import orbital_worlds.moon.frames as new
assert old is new and Camera is lazy is orbital_worlds.frames.Camera
assert new.__name__ == new.__spec__.name == "orbital_worlds.moon.frames"
assert orbital_earth.__version__ == orbital_worlds.__version__
try:
    import orbital_earth.nothing
except ModuleNotFoundError:
    print("right")
""")
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "right"
    assert "FutureWarning: orbital_earth is now orbital_worlds" in run.stderr


def test_the_old_command_runs():
    run = _python("-m", "orbital_earth", "--help")
    assert run.returncode == 0 and "serve" in run.stdout, run.stderr


def test_the_old_variables_are_read(monkeypatch):
    monkeypatch.delenv("ORBITAL_WORLDS_COMPILE", raising=False)
    monkeypatch.setenv("ORBITAL_EARTH_COMPILE", "0")
    assert setting("COMPILE", "auto") == "0"
    monkeypatch.setenv("ORBITAL_WORLDS_COMPILE", "1")
    assert setting("COMPILE", "auto") == "1"
