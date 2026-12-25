"""The Moon seen from orbit, drawn behind renders as the Earth is (`orbital_worlds.render`): the
same cameras, server, client and engines, over a product of the Moon instead of one of the Earth.

    from orbital_worlds.moon import MoonRenderer, MoonStage

    renderer = MoonRenderer("moon")                     # the product of `orbital-worlds moon-build`
    stage = MoonStage.enu(9.6, -20.1, 114e3)             # over Copernicus
    radiance = renderer.render(camera, "2026-09-22T21:30:00Z")

`orbital-worlds serve --globe <the Moon's product>` serves the Moon to the engines. What is under
it, its sources and its checks: docs/moon.md."""

import importlib

_LAZY = {
    "MoonRenderer": "render",
    "MoonStage": "frames", "circular_orbit": "frames", "eci_to_moon": "frames",
    "earth_from_moon": "frames", "spherical_to_moon": "frames",
    "sun_direction": "frames",
}  # fmt: skip


def __getattr__(name):
    if name in _LAZY:
        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def is_product(folder, body="moon"):
    """Whether `folder` is a product of the Moon, or of Mars (its meta.json says so)."""
    import json
    from pathlib import Path

    path = Path(folder) / "meta.json"
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("body") == body
    except (ValueError, AttributeError):
        return False
