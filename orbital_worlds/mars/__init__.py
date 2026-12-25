"""Mars seen from orbit, drawn behind renders as the Earth is (`orbital_worlds.render`): the same
cameras, server, client and engines, over a product of Mars instead of one of the Earth.

    from orbital_worlds.mars import MarsRenderer, MarsStage

    renderer = MarsRenderer("mars")                     # the product of `orbital-worlds mars-build`
    stage = MarsStage.enu(-13.7, -59.2, 224e3)           # over Valles Marineris
    radiance = renderer.render(camera, "2026-12-23T12:00:00Z")

`orbital-worlds serve --globe <Mars's product>` serves Mars to the engines. What is under it, its
sources and its checks: docs/mars.md."""

import importlib

_LAZY = {
    "MarsRenderer": "render",
    "MarsStage": "frames", "circular_orbit": "frames", "eci_to_mars": "frames",
    "geodetic_to_mars": "frames", "sun_direction": "frames", "season": "frames",
}  # fmt: skip


def __getattr__(name):
    if name in _LAZY:
        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
