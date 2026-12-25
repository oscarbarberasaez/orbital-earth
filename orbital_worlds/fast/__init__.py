"""Monolithic GPU kernels of the renderer (a real-time mode).

The PyTorch renderer evaluates a frame as long chains of elementwise operations over all its
rays, each a pass over arrays of millions of elements. Here each pixel is one GPU thread that
follows its ray through every stage in registers (ground hit, texture reads, the cloud and air
marches, the composition, the night terms), with the same maths, reading the renderer's
tensors in place:

    from orbital_worlds import EarthRenderer
    from orbital_worlds.fast import FastRenderer

    renderer = EarthRenderer("data/globe-2026-09-22")
    fast = FastRenderer(renderer)
    radiance = fast.render(camera, when)  # as renderer.render(camera, when)

Needs NVIDIA Warp (`pip install warp-lang`): importing this package without it raises an
ImportError. See `FastRenderer` for the options.
"""

import importlib.util

if importlib.util.find_spec("warp") is None:
    raise ImportError("orbital_worlds.fast needs NVIDIA Warp: pip install warp-lang")

from .renderer import FastRenderer, RealtimeOptions  # noqa: E402

__all__ = ["FastRenderer", "RealtimeOptions"]
