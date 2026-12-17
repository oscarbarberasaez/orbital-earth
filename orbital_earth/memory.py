"""The GPU memory plan of a renderer: from a budget (GB), the storage of the textures, the
resolution of the global layer and the rays per call of the marcher.

The products' resident memory and a render's working memory were measured on the products of
this package (a 15360 x 7680 global layer, a 51 Mpx patch, 1920 x 1080 views; RTX 5080):
per texel of the global layer ~20.3 bytes with 16-bit textures, ~12.2 with 8-bit ones (the
ground's and the clouds' colour pyramids, the clouds' optical depth and coverage), plus its
cloud tops' maps; the night lights 2.7 / 1.3 bytes (read on the first view of the night side);
a patch 34 / 30 bytes per pixel; a render ~0.1 GB plus ~0.9 KB per ray of a call (a call
takes at most the image's rays). Loading the global layer holds its float32 own reflectance
and the coverage's computation for a while (~16.5 bytes per texel of the loaded resolution),
a patch ~10 bytes per pixel. The plan keeps 10 % of the budget (and 0.15 GB) for the
allocator's fragmentation and the compiler's workspace.

The plan takes the first of these that fits, in order of fidelity: 16-bit textures; 8-bit sRGB
textures (luminance within 0.5 %); the global layer at half its resolution (5.2 km texels);
at a quarter (10.4 km). Then as many rays per call as the rest allows (more rays, fewer calls:
faster), between 0.25 and 4 million.
"""

import json
import math
from pathlib import Path

GB = 2**30
GLOBE_BYTES = {16: 20.3, 8: 12.2}  # per texel of the global layer
LIGHTS_BYTES = {16: 2.67, 8: 1.34}
PATCH_BYTES = {16: 34.0, 8: 30.0}  # per pixel of a patch
LOAD_BYTES = 16.5  # per texel while the global layer loads (its own reflectance, coverage)
PATCH_LOAD_BYTES = 10.0  # per pixel while a patch loads
TOPS_BYTES = 0.085 * GB  # the cloud tops' maps (1/16 of the layer, float32)
WORK_FLOOR = 0.1 * GB  # a render's memory besides its rays
WORK_PER_RAY = 900.0  # bytes per ray of a call
HEADROOM, HEADROOM_FIXED = 0.9, 0.15 * GB  # the share of the budget planned on, less this
CHUNK_MIN, CHUNK_MAX = 250_000, 4_000_000
OPTIONS = ((16, 1), (8, 1), (8, 2), (8, 4))  # (texture bits, reduction of the global layer)


def _shape(folder, name):
    if folder is None or not isinstance(folder, (str, Path)):
        return None
    path = Path(folder).expanduser() / name
    if not path.exists():
        return None
    return tuple(json.loads(path.read_text(encoding="utf-8"))["shape"])


def plan(budget_gb, globe=None, patch=None, texture_bits=None, reduce=None, chunk=None,
         patch_px=None):  # fmt: skip
    """The memory plan (dict) for a renderer of the global product in folder `globe` and the
    patch in folder `patch` (either None or already loaded: not counted) within `budget_gb`.
    `texture_bits`, `reduce`, `chunk`: fixed by the caller instead of chosen. Keys:
    "texture_bits", "reduce", "chunk", "resident_gb" (the products), "lights_gb", "peak_gb"
    (the products, the lights and a render), "budget_gb". `patch_px`: the texels of a patch
    instead (a tiled product's assembled patch, plus its load: twice that). Raises
    MemoryError if nothing fits."""
    g_shape = _shape(globe, "globe.json")
    p_shape = _shape(patch, "patch.json")
    if patch_px is not None:
        p_shape = (2 * int(patch_px), 1)  # the patch and, while a new one loads, its sources
    budget = float(budget_gb) * GB
    usable = budget * HEADROOM - HEADROOM_FIXED
    options = [(b, r) for b, r in OPTIONS
               if (texture_bits is None or b == texture_bits) and (reduce is None or r == reduce)]
    if not options:  # a combination outside the list: as asked
        options = [(texture_bits or 16, reduce or 1)]
    need = None
    for bits, red in options:
        texels = 0 if g_shape is None else g_shape[0] * g_shape[1] / red**2
        patch_px = 0 if p_shape is None else p_shape[0] * p_shape[1]
        globe_b = texels * GLOBE_BYTES[bits] + (TOPS_BYTES if g_shape else 0)
        resident = globe_b + patch_px * PATCH_BYTES[bits]
        lights = texels * LIGHTS_BYTES[bits]
        load = max(globe_b + texels * LOAD_BYTES, resident + patch_px * PATCH_LOAD_BYTES)
        rays = chunk or CHUNK_MIN
        peak = resident + lights + WORK_FLOOR + rays * WORK_PER_RAY
        if need is None or peak < need[0]:
            need = (peak, bits, red)
        if peak > usable or load > usable:
            continue
        if chunk is None:
            spare = usable - resident - lights - WORK_FLOOR
            rays = int(min(CHUNK_MAX, spare / WORK_PER_RAY)) // 50_000 * 50_000
            rays = max(CHUNK_MIN, rays)
        return {"texture_bits": bits, "reduce": red, "chunk": rays,
                "resident_gb": round(resident / GB, 2), "lights_gb": round(lights / GB, 2),
                "peak_gb": round((resident + lights + WORK_FLOOR + rays * WORK_PER_RAY) / GB, 2),
                "budget_gb": round(budget / GB, 2)}  # fmt: skip
    raise MemoryError(
        f"the products need at least {math.ceil(need[0] / GB * 10) / 10} GB of GPU memory "
        f"({need[1]}-bit textures, the global layer at 1/{need[2]}); the budget is "
        f"{budget / GB:.1f} GB (~{usable / GB:.1f} usable): render on the CPU, or build a "
        f"smaller patch")


def expandable_segments():
    """Let PyTorch's CUDA allocator grow its segments instead of caching blocks of fixed sizes
    (loading builds and frees maps of many sizes: with fixed blocks ~1 GB of a 4 GB budget can
    end up reserved but unusable). Unless PYTORCH_CUDA_ALLOC_CONF already sets the allocator."""
    import contextlib
    import os
    import sys

    import torch

    if sys.platform == "win32" or "PYTORCH_CUDA_ALLOC_CONF" in os.environ:
        return
    with contextlib.suppress(AttributeError, RuntimeError):  # older PyTorch, unsupported
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")


def default_budget(device, memory_fraction=None):
    """The GPU memory (GB) a renderer may plan on: what is free on the device now (the CUDA
    context and other processes already out); within `memory_fraction` of the device's total
    when given, else within a share this process was already held to (by
    torch.cuda.set_per_process_memory_fraction, e.g. by its host application), less what this
    process already holds."""
    import torch

    free, total = torch.cuda.mem_get_info(device)
    budget = free
    fraction = memory_fraction
    if fraction is None and hasattr(torch.cuda.memory, "get_per_process_memory_fraction"):
        fraction = torch.cuda.memory.get_per_process_memory_fraction(device)
    if fraction is not None and float(fraction) < 1.0:
        held = torch.cuda.memory_reserved(device)
        budget = min(budget, total * float(fraction) - held)
    return max(budget, 0.0) / GB


__all__ = ["default_budget", "expandable_segments", "plan"]
