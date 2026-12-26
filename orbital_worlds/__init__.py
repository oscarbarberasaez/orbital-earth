"""orbital-worlds: a physically based Earth, Moon and Mars seen from orbit, to compose behind
renders.

    from orbital_worlds import Camera, EarthRenderer

    renderer = EarthRenderer("data/globe-2026-09-22", patch="data/patch-scene")
    camera = Camera.over(20.0, -157.0, 420e3, 19.0, -155.5, 1920, 1080, 60.0)
    radiance = renderer.render(camera, "2026-09-22T21:30:00Z")
    image = renderer.to_srgb(radiance, camera, "2026-09-22T21:30:00Z")
"""

import importlib

# imported when first used (PEP 562): `orbital_worlds.frames` (the Sun, the frames, cameras) then
# needs NumPy alone, as in the Python of Blender, MuJoCo or Isaac Sim; the renderer needs PyTorch
_LAZY = {
    "Atmosphere": "atmosphere",
    "Camera": "frames", "eci_to_ecef": "frames", "enu_axes": "frames", "look_at": "frames",
    "spherical_to_ecef": "frames", "sun_direction": "frames", "sun_irradiance": "frames",
    "CameraModel": "radiometry", "fit_k_rgb": "radiometry",
    "AutoExposure": "sensor", "Sensor": "sensor", "SensorProfile": "sensor",
    "EarthRenderer": "render", "composite_hdr": "render", "composite_ldr": "render",
    "sunlight": "render", "write_hdr": "render",
}  # fmt: skip


def __getattr__(name):
    if name in _LAZY:
        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__version__ = "2.0.0"
__all__ = [
    "Atmosphere",
    "AutoExposure",
    "Camera",
    "CameraModel",
    "EarthRenderer",
    "Sensor",
    "SensorProfile",
    "composite_hdr",
    "composite_ldr",
    "sunlight",
    "eci_to_ecef",
    "enu_axes",
    "fit_k_rgb",
    "look_at",
    "spherical_to_ecef",
    "sun_direction",
    "sun_irradiance",
    "write_hdr",
]
